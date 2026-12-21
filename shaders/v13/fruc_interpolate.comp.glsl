/*
 * Copyright (C) 2026 Philip Langdale <philipl@overt.org>
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#pragma shader_stage(compute)

#extension GL_EXT_shader_image_load_formatted : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require

layout (local_size_x_id = 253, local_size_y_id = 254, local_size_z_id = 255) in;

layout (set = 0, binding = 0) uniform sampler2D f0_img[];
layout (set = 0, binding = 1) uniform sampler2D f1_img[];
layout (set = 0, binding = 2) uniform writeonly image2D out_img[];

/* Forward (f0 -> f1) and backward (f1 -> f0) flow fields. The NV optical flow
 * engine writes signed fixed point (S10.5) vectors, sampled here as raw
 * integers; dividing by 32 (2^5) yields correct values. */
layout (set = 0, binding = 3) uniform isampler2D flow_fwd;
layout (set = 0, binding = 4) uniform isampler2D flow_bwd;

#define FLOW_FIXED_POINT_SCALE (1.0 / 32.0)

/* The flow is anchored on the f0/f1 grids, not the intermediate frame; the
 * source position on each grid is recovered by Picard iteration, on the
 * vector of the grid cell for all steps but the last. */
#define PICARD_ITERS 2

/* Standing still is a hypothesis like the two flows, and the only one that
 * leaves text and logos over a moving picture exactly as they are. But
 * wherever something passes over a plain background faster than it is wide,
 * the two frames agree in place as well, on the background. So it is preferred
 * by PROVEN only where an outline stands still, and elsewhere has to be better
 * than moving by UNPROVEN. An outline is a luma range of OUTLINE_LO..HI in
 * the block the sample is in, see below; it stands still when the two frames
 * differ there by less than CHANGED_LO..HI of that range. */
#define UNPROVEN   0.08
#define PROVEN     0.004
#define OUTLINE_LO 0.03
#define OUTLINE_HI 0.06
#define CHANGED_LO 0.15
#define CHANGED_HI 0.40
/* Luma difference over which the two best hypotheses share the sample. */
#define SHARE 0.008
/* Luma difference from which no hypothesis is trusted: something appears,
 * disappears or is uncovered there, and the two frames are faded in place. */
#define MISMATCH_LO 0.08
#define MISMATCH_HI 0.20

/* A place counts as textured from this luma range on, and as explained when
 * standing still or its flow leaves less than this of a luma difference. */
#define TEXTURED  0.04
#define EXPLAINED 0.04

/* Across a cut there is nothing to interpolate, and the nearer frame is shown
 * as it is. A pair is a cut when most of the frame, or most of what is
 * textured in it, is explained neither by a flow nor by standing still: the
 * one tells a cut between plain or dark scenes, the other a cut between scenes
 * that are alike in most places. Every workgroup looks at the same
 * SUMMARY_W x SUMMARY_H places of the frame, one place an invocation, and so
 * comes to the same conclusion. CUT_LO..HI is the share left unexplained, of
 * all the places or of the textured ones, whichever is larger; fewer than
 * CUT_FEW of the places being textured counts as that many, so that a few
 * stray ones in a plain picture make no cut. */
#define SUMMARY_W 16
#define SUMMARY_H 9
#define SUMMARY   (SUMMARY_W * SUMMARY_H)
#define CUT_LO    0.30
#define CUT_HI    0.50
#define CUT_FEW   0.10

/* Where a subtitle comes or goes, the hypotheses hold for some samples and
 * not for their neighbours, which leaves the letters in shreds. So where much
 * of what has an outline is in one of the two frames only, the frames are
 * faded in place for all samples around. The frame is looked at in blocks of
 * BLOCK luma samples a side, one block an invocation: a block is in one frame
 * only when its luma range is at least CONTRAST and neither standing still nor
 * its flow leaves less than UNEXPLAINED of a difference. TROUBLE_LO..HI is
 * the share of such blocks among the textured ones up to AROUND blocks away;
 * fewer than TROUBLE_FEW of the blocks being textured counts as that many. */
#define BLOCK       4.0
#define AROUND      4
#define CONTRAST    0.20
#define UNEXPLAINED 0.12
#define TROUBLE_LO  0.20
#define TROUBLE_HI  0.40
#define TROUBLE_FEW 0.15

layout (push_constant, scalar) uniform pushConstants {
    float t;          /* interpolation position in [0, 1] between f0 and f1 */
    int planes;
    vec4 luma_weights[4]; /* per-plane RGB->Y weights, matching the grayscale pass */
    /* Visible extent of each plane. Neither the source textures nor the output
     * storage images need match it: a hardware decoder allocates its frames
     * padded up to its alignment, and the output frames context may be the
     * reused input context or a fresh visible sized one. Everything below works
     * in this visible space and converts on each access. */
    vec2 plane_size[4];
};

#define luma_size (plane_size[0]) /* what the flow vectors are expressed against */

/* What the invocations of a workgroup tell each other: one value each. */
#define SCRATCH 1024
shared float scratch_a[SCRATCH];
shared float scratch_b[SCRATCH];
shared float scratch_c[SCRATCH];
shared float summary[SUMMARY];
shared float shared_cut;

/* Convert a coordinate normalized against a plane's visible extent into the
 * source texture's own normalized space. The identity unless that source image
 * is padded. */
vec2 f0_uv(vec2 p, int i) { return p * (plane_size[i] / vec2(textureSize(f0_img[i], 0))); }
vec2 f1_uv(vec2 p, int i) { return p * (plane_size[i] / vec2(textureSize(f1_img[i], 0))); }

/* The weighted luma the grayscale pass feeds the flow engine. */
float luma0(vec2 p)
{
    float l = 0.0;
    for (int q = 0; q < planes; q++)
        if (luma_weights[q] != vec4(0.0))
            l += dot(texture(f0_img[q], f0_uv(p, q)), luma_weights[q]);
    return l;
}

float luma1(vec2 p)
{
    float l = 0.0;
    for (int q = 0; q < planes; q++)
        if (luma_weights[q] != vec4(0.0))
            l += dot(texture(f1_img[q], f1_uv(p, q)), luma_weights[q]);
    return l;
}

/* A sharper read than the sampler's, of a plane with the given visible extent
 * at a position normalized against it: bilinear reads soften what moves by a
 * fraction of a sample, in every made-up frame and in none of the others.
 * Catmull-Rom from five bilinear reads, the four corners left out, and kept
 * within what the reads returned so that edges do not ring. */
vec4 sharp(sampler2D img, vec2 extent, vec2 p)
{
    vec2 size = vec2(textureSize(img, 0));
    vec2 at = p * extent;
    vec2 centre = floor(at - 0.5) + 0.5;
    vec2 f = at - centre;
    vec2 f2 = f * f, f3 = f2 * f;
    vec2 w0 = -0.5 * f3 + f2 - 0.5 * f;
    vec2 w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
    vec2 w3 = 0.5 * f3 - 0.5 * f2;
    vec2 w12 = 1.0 - w0 - w3;
    vec2 mid = centre + w2 / w12;
    /* Not into the padding of the image. */
    vec2 last = extent - 0.5;

    vec4 a = texture(img, clamp(vec2(mid.x, centre.y - 1.0), vec2(0.5), last) / size);
    vec4 b = texture(img, clamp(vec2(centre.x - 1.0, mid.y), vec2(0.5), last) / size);
    vec4 c = texture(img, clamp(mid, vec2(0.5), last) / size);
    vec4 d = texture(img, clamp(vec2(centre.x + 2.0, mid.y), vec2(0.5), last) / size);
    vec4 e = texture(img, clamp(vec2(mid.x, centre.y + 2.0), vec2(0.5), last) / size);

    vec4 wx = vec4(w12.x * w0.y, w0.x * w12.y, w12.x * w12.y, w3.x * w12.y);
    float wy = w12.x * w3.y;
    vec4 sum = a * wx.x + b * wx.y + c * wx.z + d * wx.w + e * wy;
    return clamp(sum / (wx.x + wx.y + wx.z + wx.w + wy),
                 min(min(min(a, b), min(c, d)), e), max(max(max(a, b), max(c, d)), e));
}

/* A cell of the flow field covers grid x grid luma samples; the field as a
 * whole may reach past the visible frame. */
float flow_grid(isampler2D flow)
{
    return ceil(luma_size.x / float(textureSize(flow, 0).x) - 0.01);
}

/* Normalized flow at a normalized position, read bilinearly between the four
 * vectors around it: the flow format cannot be filtered, and one vector per
 * grid cell tears the picture along the cell borders wherever the motion
 * changes. */
vec2 flow_at(isampler2D flow, vec2 p)
{
    vec2 size = vec2(textureSize(flow, 0));
    vec2 c = p * luma_size / flow_grid(flow) - 0.5;
    vec2 f = fract(c);
    vec2 corner = (floor(c) + 1.0) / size;
    vec4 x = vec4(textureGather(flow, corner, 0));
    vec4 y = vec4(textureGather(flow, corner, 1));
    vec4 w = vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
    return vec2(dot(x, w), dot(y, w)) * FLOW_FIXED_POINT_SCALE / luma_size;
}

/* Flow in luma samples of the cell a position in luma samples is in. */
vec2 flow_of(isampler2D flow, vec2 at)
{
    ivec2 cell = clamp(ivec2(at / flow_grid(flow)), ivec2(0), textureSize(flow, 0) - 1);
    return vec2(texelFetch(flow, cell, 0).xy) * FLOW_FIXED_POINT_SCALE;
}

/* Around a position in luma samples: the luma difference that standing still
 * (x), the forward flow (y) and the backward flow (z) leave between the two
 * frames, and the luma range (w). Five taps on sample corners, each the mean
 * of four samples. */
vec4 survey(vec2 at)
{
    vec2 fwd = flow_of(flow_fwd, at);
    vec2 bwd = flow_of(flow_bwd, at);

    vec3 left = vec3(0.0);
    vec2 lo = vec2(1.0), hi = vec2(0.0);
    for (int k = 0; k < 5; k++) {
        vec2 q = at + (k == 0 ? vec2(0.0) : 2.0 * vec2((k & 1) * 2 - 1, (k & 2) - 1));
        float a = luma0(q / luma_size), b = luma1(q / luma_size);
        left += vec3(abs(a - b),
                     abs(a - luma1((q + fwd) / luma_size)),
                     abs(b - luma0((q + bwd) / luma_size)));
        lo = min(lo, vec2(a, b));
        hi = max(hi, vec2(a, b));
    }

    return vec4(left / 5.0, max(hi.x - lo.x, hi.y - lo.y));
}

/* The two hypotheses that match best so far: motion from f0 to f1 as a
 * normalized displacement, and the luma difference it leaves. */
vec2  best_v[2];
float best_cost[2];

void consider(vec2 v, float cost)
{
    if (cost < best_cost[0]) {
        best_cost[1] = best_cost[0];
        best_v[1]    = best_v[0];
        best_cost[0] = cost;
        best_v[0]    = v;
    } else if (cost < best_cost[1]) {
        best_cost[1] = cost;
        best_v[1]    = v;
    }
}

/* A hypothesis says that what is at base in the frame to make was at
 * base - t * v in f0 and will be at base + (1 - t) * v in f1. It is judged by
 * how alike the two frames are there, and cannot be where one of the two is
 * outside the frame: what the border repeats there matches by accident. */
float match(vec2 base, vec2 v)
{
    vec2 p0 = base - t * v;
    vec2 p1 = base + (1.0 - t) * v;
    if (any(lessThan(min(p0, p1), vec2(0.0))) || any(greaterThan(max(p0, p1), vec2(1.0))))
        return 1e3;
    return abs(luma0(p0) - luma1(p1));
}

/* What a hypothesis makes of a sample of plane i at p. The planes that luma is
 * made of are read sharply, unless the hypothesis is to stand still, which
 * reads the samples themselves. */
vec4 along(int i, vec2 p, vec2 v)
{
    if (v == vec2(0.0) || luma_weights[i] == vec4(0.0))
        return mix(texture(f0_img[i], f0_uv(p - t * v, i)),
                   texture(f1_img[i], f1_uv(p + (1.0 - t) * v, i)), t);
    return mix(sharp(f0_img[i], plane_size[i], p - t * v),
               sharp(f1_img[i], plane_size[i], p + (1.0 - t) * v), t);
}

void main()
{
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    int me = int(gl_LocalInvocationIndex);
    ivec2 group = ivec2(gl_WorkGroupSize.xy);
    int capacity = min(SCRATCH, group.x * group.y);

    /* The invocations cover the first plane, which the flow is expressed
     * against. Bound the pass by its visible extent, not by either image's
     * allocation: a padded source would let invocations run past the end of a
     * visible sized output, and a padded output would have us synthesise pixels
     * the flow field does not cover. */
    bool inside = all(lessThan(vec2(pos), luma_size));
    vec2 base = (vec2(pos) + 0.5) / luma_size;

    /* Is the pair a cut? A place counts 1 when it is textured, another 256
     * when it is textured and left unexplained, and 65536 when it is left
     * unexplained. */
    int places = min(SUMMARY, capacity);
    if (me < places) {
        vec2 at = luma_size * (0.04 + 0.92 * (vec2(me % SUMMARY_W, me / SUMMARY_W) + 0.5) /
                                             vec2(SUMMARY_W, SUMMARY_H));
        vec4 s = survey(floor(at));
        /* What f0 shows is gone from f1, and what f1 shows was not in f0. */
        bool unexplained = min(s.x, min(s.y, s.z)) > EXPLAINED;
        bool textured = s.w > TEXTURED;
        summary[me] = (textured ? 1.0 : 0.0) + (textured && unexplained ? 256.0 : 0.0) +
                      (unexplained ? 65536.0 : 0.0);
    }

    /* Is there trouble around? The blocks that the samples of this workgroup
     * can have around them: */
    ivec2 first = ivec2(floor(vec2(gl_WorkGroupID.xy * gl_WorkGroupSize.xy) / BLOCK)) - AROUND;
    ivec2 count = ivec2(ceil(vec2(group) / BLOCK)) + 2 * AROUND + 1;
    bool  survey_blocks = count.x * count.y <= capacity;
    bool  mine = survey_blocks && me < count.x * count.y;
    ivec2 block = ivec2(me % count.x, me / count.x);

    /* In scratch_a, a block counts 1 when it is textured and another 256 when
     * it is in one frame only. In scratch_c, how sure it is that an outline
     * stands still in the block. */
    if (mine) {
        vec2 at = (vec2(first + block) + 0.5) * BLOCK;
        float found = 0.0, proof = 0.0;
        if (all(greaterThan(at, vec2(0.0))) && all(lessThan(at, luma_size))) {
            vec4 s = survey(at);
            bool once = s.w > CONTRAST &&
                        (min(s.x, s.y) > UNEXPLAINED || min(s.x, s.z) > UNEXPLAINED);
            found = s.w > TEXTURED ? (once ? 257.0 : 1.0) : 0.0;
            proof = smoothstep(OUTLINE_LO, OUTLINE_HI, s.w) *
                    (1.0 - smoothstep(CHANGED_LO, CHANGED_HI, s.x / max(s.w, 1e-4)));
        }
        scratch_a[me] = found;
        scratch_c[me] = proof;
    }
    memoryBarrierShared();
    barrier();
    if (me == 0) {
        float sum = 0.0;
        for (int k = 0; k < places; k++)
            sum += summary[k];
        float unexplained = floor(sum / 65536.0);
        sum -= 65536.0 * unexplained;
        float both = floor(sum / 256.0);
        float textured = sum - 256.0 * both;
        shared_cut = max(unexplained / float(places), both / max(textured, CUT_FEW * float(places)));
    }
    /* In scratch_b, the blocks summed along the row. */
    if (mine) {
        float sum = 0.0;
        for (int k = max(block.x - AROUND, 0); k <= min(block.x + AROUND, count.x - 1); k++)
            sum += scratch_a[block.y * count.x + k];
        scratch_b[me] = sum;
    }
    memoryBarrierShared();
    barrier();
    float cut = smoothstep(CUT_LO, CUT_HI, shared_cut);

    /* All the invocations of the workgroup have to get this far. */
    if (!inside)
        return;

    float trouble = 0.0;
    float proof = 0.0;
    if (survey_blocks) {
        ivec2 here = ivec2(floor((vec2(pos) + 0.5) / BLOCK)) - first;
        proof = scratch_c[here.y * count.x + here.x];
        float sum = 0.0;
        for (int k = -AROUND; k <= AROUND; k++)
            sum += scratch_b[(here.y + k) * count.x + here.x];
        float once = floor(sum / 256.0);
        float textured = sum - 256.0 * once;
        float window = float((2 * AROUND + 1) * (2 * AROUND + 1));
        trouble = smoothstep(TROUBLE_LO, TROUBLE_HI, once / max(textured, TROUBLE_FEW * window));
    }

    float share = 0.0;
    float mismatch = 0.0;
    best_cost[0] = best_cost[1] = 1e9;
    best_v[0] = best_v[1] = vec2(0.0);

    if (cut < 1.0) {
        vec2 s0 = base;
        vec2 s1 = base;
        for (int k = 1; k < PICARD_ITERS; k++) {
            s0 = base - t * flow_of(flow_fwd, s0 * luma_size) / luma_size;
            s1 = base - (1.0 - t) * flow_of(flow_bwd, s1 * luma_size) / luma_size;
        }
        s0 = base - t * flow_at(flow_fwd, s0);
        s1 = base - (1.0 - t) * flow_at(flow_bwd, s1);

        float a = luma0(base), b = luma1(base);
        vec2 f = flow_at(flow_fwd, s0);
        vec2 r = -flow_at(flow_bwd, s1);
        consider(vec2(0.0), abs(a - b) + mix(UNPROVEN, -PROVEN, proof));
        consider(f, match(base, f));
        consider(r, match(base, r));

        share = exp(-(best_cost[1] - best_cost[0]) / SHARE);
        mismatch = smoothstep(MISMATCH_LO, MISMATCH_HI, best_cost[0]);
    }

    for (int i = 0; i < planes; i++) {
        /* A plane with fewer samples than the first is written, sample by
         * sample, by the invocation of the first sample of the first plane
         * that the sample covers, with what was found there. */
        vec2 size = plane_size[i];
        vec2 scale = luma_size / size;
        ivec2 at = ivec2(floor((vec2(pos) + 0.5) / scale));
        if (ivec2(ceil(vec2(at) * scale - 1e-3)) != pos)
            continue;

        vec2 p = (vec2(at) + 0.5) / size;
        vec4 z0 = texture(f0_img[i], f0_uv(p, i));
        vec4 z1 = texture(f1_img[i], f1_uv(p, i));
        vec4 near = t < 0.5 ? z0 : z1;

        if (cut >= 1.0) {
            imageStore(out_img[i], at, near);
            continue;
        }

        vec4 result = along(i, p, best_v[0]);
        if (share > 0.02)
            result = (result + share * along(i, p, best_v[1])) / (1.0 + share);

        result = mix(result, mix(z0, z1, t), max(mismatch, trouble));
        result = mix(result, near, cut);

        imageStore(out_img[i], at, result);
    }
}
