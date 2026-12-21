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

/* What the analysis of the pair left, see fruc_analyse: in aux[1], how much
 * of what has an outline around a place is in one of the two frames only; in
 * aux[2] and aux[3] the two flows in luma samples, which unlike the fields
 * above can be filtered; in stats, how much of the pair is in one frame only. */
layout (set = 0, binding = 5) uniform sampler2D aux[4];
layout (set = 0, binding = 6) uniform sampler2D stats;

/* The flow is anchored on the f0/f1 grids, not the intermediate frame; the
 * source position on each grid is recovered by Picard iteration. */
#define PICARD_ITERS 5
#define PICARD_OMEGA 0.6

/* Standing still is a hypothesis like the two flows, and the only one that
 * leaves text and logos over a moving picture exactly as they are. But
 * wherever something passes over a plain background faster than it is wide,
 * the two frames agree in place as well, on the background. So it competes
 * on equal terms only where an outline stands still, and elsewhere has to
 * be better than moving by UNPROVEN. An outline is a luma range of
 * OUTLINE_LO..HI around the sample; it stands still when the two frames
 * differ there by less than CHANGED_LO..HI of that range. */
#define UNPROVEN   0.04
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

/* Where much of what has an outline is in one of the two frames only - a
 * subtitle that comes or goes - the hypotheses hold for some samples and not
 * for their neighbours, and the two frames are faded in place for all of
 * them. TROUBLE_LO..HI is the share of the outlines around; fewer than
 * TROUBLE_FEW of the flow vectors having one counts as that many. */
#define TROUBLE_LO  0.30
#define TROUBLE_HI  0.60
#define TROUBLE_FEW 0.15

/* Across a cut there is nothing to interpolate, and the nearer frame is shown
 * as it is. A pair is a cut when this share of its outlines is in f0 only
 * and in f1 only at once. */
#define CUT_LO 0.30
#define CUT_HI 0.50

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

/* Where a normalized position is in the images of the analysis, which have a
 * texel per flow vector: a vector covers grid x grid luma samples, and the
 * field as a whole may reach past the visible frame. */
vec2 aux_uv(vec2 p)
{
    vec2 size = vec2(textureSize(aux[1], 0));
    float grid = ceil(luma_size.x / size.x - 0.01);
    return p * luma_size / (grid * size);
}

/* Normalized flow at a normalized position, read bilinearly: one vector per
 * grid cell tears the picture along the cell borders wherever the motion
 * changes. */
vec2 flow_fwd_at(vec2 p) { return texture(aux[2], aux_uv(p)).xy / luma_size; }
vec2 flow_bwd_at(vec2 p) { return texture(aux[3], aux_uv(p)).xy / luma_size; }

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
 * how alike the two frames are there. */
float match(vec2 base, vec2 v)
{
    return abs(luma0(base - t * v) - luma1(base + (1.0 - t) * v));
}

void main()
{
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    float cut = smoothstep(CUT_LO, CUT_HI, texelFetch(stats, ivec2(0), 0).x);

    /* The hypotheses only depend on plane size, so they are cached and re-used
     * if the next plane is the same size. */
    vec2  cached_size = vec2(0.0);
    float share = 0.0;
    float mismatch = 0.0;
    float trouble = 0.0;

    for (int i = 0; i < planes; i++) {
        /* Bound the pass by the visible extent, not by either image's allocation:
         * a padded source would let invocations run past the end of a visible
         * sized output, and a padded output would have us synthesise pixels the
         * flow field does not cover. */
        vec2 size = plane_size[i];
        if (any(greaterThanEqual(vec2(pos), size)))
            continue;

        vec2 base = (vec2(pos) + 0.5) / size;
        vec4 z0 = texture(f0_img[i], f0_uv(base, i));
        vec4 z1 = texture(f1_img[i], f1_uv(base, i));
        vec4 near = t < 0.5 ? z0 : z1;

        if (cut >= 1.0) {
            imageStore(out_img[i], pos, near);
            continue;
        }

        if (size != cached_size) {
            cached_size = size;

            vec2 s0 = base;
            vec2 s1 = base;
            for (int k = 0; k < PICARD_ITERS; k++) {
                s0 = mix(s0, base - t * flow_fwd_at(s0), PICARD_OMEGA);
                s1 = mix(s1, base - (1.0 - t) * flow_bwd_at(s1), PICARD_OMEGA);
            }

            /* Is there an outline here, and does it stand still? */
            float a = luma0(base), b = luma1(base);
            float changed = abs(a - b);
            vec2 lo = vec2(a, b), hi = lo;
            for (int k = 0; k < 4; k++) {
                vec2 q = base + 2.0 * vec2((k & 1) * 2 - 1, (k & 2) - 1) / luma_size;
                vec2 l = vec2(luma0(q), luma1(q));
                changed += abs(l.x - l.y);
                lo = min(lo, l);
                hi = max(hi, l);
            }
            float outline = max(hi.x - lo.x, hi.y - lo.y);
            float proof = smoothstep(OUTLINE_LO, OUTLINE_HI, outline) *
                          (1.0 - smoothstep(CHANGED_LO, CHANGED_HI, changed / (5.0 * max(outline, 1e-4))));

            best_cost[0] = best_cost[1] = 1e9;
            best_v[0] = best_v[1] = vec2(0.0);

            vec2 f = flow_fwd_at(s0);
            vec2 r = -flow_bwd_at(s1);
            consider(vec2(0.0), abs(a - b) + UNPROVEN * (1.0 - proof));
            consider(f, match(base, f));
            consider(r, match(base, r));

            share = exp(-(best_cost[1] - best_cost[0]) / SHARE);
            mismatch = smoothstep(MISMATCH_LO, MISMATCH_HI, best_cost[0]);

            vec4 around = texture(aux[1], aux_uv(base));
            trouble = smoothstep(TROUBLE_LO, TROUBLE_HI, around.z / max(around.w, TROUBLE_FEW));
        }

        vec4 result = mix(texture(f0_img[i], f0_uv(base - t * best_v[0], i)),
                          texture(f1_img[i], f1_uv(base + (1.0 - t) * best_v[0], i)), t);
        if (share > 0.02) {
            vec4 second = mix(texture(f0_img[i], f0_uv(base - t * best_v[1], i)),
                              texture(f1_img[i], f1_uv(base + (1.0 - t) * best_v[1], i)), t);
            result = (result + share * second) / (1.0 + share);
        }

        result = mix(result, mix(z0, z1, t), max(mismatch, trouble));
        result = mix(result, near, cut);

        imageStore(out_img[i], pos, result);
    }
}
