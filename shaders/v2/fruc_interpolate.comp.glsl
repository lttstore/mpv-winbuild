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

/* What the analysis of the pair left, see fruc_analyse: aux[0] and aux[1] hold
 * the forward and backward flow in luma samples, which unlike the fields
 * above can be filtered. */
layout (set = 0, binding = 5) uniform sampler2D aux[4];
layout (set = 0, binding = 6) uniform sampler2D stats;

/* The share of the textured places that nothing explains from which on the
 * pair is taken for a cut, and the nearer frame shown as it is. */
#define CUT_LO 0.35
#define CUT_HI 0.55

/* The flow is anchored on the f0/f1 grids, not the intermediate frame; the
 * source position on each grid is recovered by Picard iteration. */
#define PICARD_ITERS 5
#define PICARD_OMEGA 0.6

/* Where the four flow vectors around a position differ by more than this many
 * pixels, a motion boundary runs through them and each is tried on its own. */
#define BOUNDARY_PX 0.75
/* How much better, in luma, a moving candidate has to match than standing still. */
#define STILL_BIAS 0.006
/* Luma difference over which the two best candidates share the pixel. */
#define SHARE 0.008
/* Luma difference between the two source frames from which no candidate is
 * trusted, and the nearer frame is shown as it is. */
#define MISMATCH_LO 0.08
#define MISMATCH_HI 0.20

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

/* The four flow vectors around a normalized position, as normalized
 * displacements, and the weights of a bilinear read between them. One vector
 * per grid cell tears the picture along the cell borders wherever the motion
 * changes. */
void flow_around(sampler2D flow, vec2 p, out vec2 v[4], out vec4 w)
{
    vec2 size = vec2(textureSize(flow, 0));
    /* A cell of the flow field covers grid x grid luma samples; the field as a
     * whole may reach past the visible frame. */
    float grid = ceil(luma_size.x / size.x - 0.01);
    vec2 c = p * luma_size / grid - 0.5;
    vec2 f = fract(c);
    vec2 corner = (floor(c) + 1.0) / size;
    vec4 x = textureGather(flow, corner, 0);
    vec4 y = textureGather(flow, corner, 1);
    for (int k = 0; k < 4; k++)
        v[k] = vec2(x[k], y[k]) / luma_size;
    w = vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
}

vec2 flow_at(sampler2D flow, vec2 p)
{
    vec2 size = vec2(textureSize(flow, 0));
    float grid = ceil(luma_size.x / size.x - 0.01);
    return texture(flow, p * luma_size / (grid * size)).xy / luma_size;
}

/* The two candidates that match best so far: motion from f0 to f1 as a
 * normalized displacement, and the luma difference it leaves. */
vec2  best_v[2];
float best_cost[2];

/* A candidate says that what is at base in the frame to make was at
 * base - t * v in f0 and will be at base + (1 - t) * v in f1. It is judged by
 * how alike the two frames are there. */
void consider(vec2 base, vec2 v, float handicap)
{
    float cost = abs(luma0(base - t * v) - luma1(base + (1.0 - t) * v)) + handicap;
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

void main()
{
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);

    /* The candidates only depend on plane size, so they are cached and re-used
     * if the next plane is the same size. */
    vec2  cached_size = vec2(0.0);
    float share = 0.0;
    float mismatch = 0.0;
    float cut = smoothstep(CUT_LO, CUT_HI, texelFetch(stats, ivec2(0), 0).x);

    for (int i = 0; i < planes; i++) {
        /* Bound the pass by the visible extent, not by either image's allocation:
         * a padded source would let invocations run past the end of a visible
         * sized output, and a padded output would have us synthesise pixels the
         * flow field does not cover. */
        vec2 size = plane_size[i];
        if (any(greaterThanEqual(vec2(pos), size)))
            continue;

        vec2 base = (vec2(pos) + 0.5) / size;

        /* Across a cut there is nothing to interpolate. */
        if (cut >= 1.0) {
            imageStore(out_img[i], pos, t < 0.5 ? texture(f0_img[i], f0_uv(base, i))
                                                : texture(f1_img[i], f1_uv(base, i)));
            continue;
        }

        if (size != cached_size) {
            cached_size = size;

            vec2 s0 = base;
            vec2 s1 = base;
            for (int k = 0; k < PICARD_ITERS; k++) {
                s0 = mix(s0, base - t * flow_at(aux[0], s0), PICARD_OMEGA);
                s1 = mix(s1, base - (1.0 - t) * flow_at(aux[1], s1), PICARD_OMEGA);
            }

            vec2 fv[4], bv[4];
            vec4 fw, bw;
            flow_around(aux[0], s0, fv, fw);
            flow_around(aux[1], s1, bv, bw);
            vec2 f = fv[0] * fw[0] + fv[1] * fw[1] + fv[2] * fw[2] + fv[3] * fw[3];
            vec2 b = bv[0] * bw[0] + bv[1] * bw[1] + bv[2] * bw[2] + bv[3] * bw[3];

            best_cost[0] = best_cost[1] = 1e9;
            best_v[0] = best_v[1] = vec2(0.0);

            /* Standing still comes first and with a head start: where the two
             * frames agree in place, flow that says otherwise is spurious, and
             * text and logos over a moving picture are left exactly as they are. */
            consider(base, vec2(0.0), -STILL_BIAS);
            consider(base, f, 0.0);
            consider(base, -b, 0.0);

            float fspread = 0.0, bspread = 0.0;
            for (int k = 0; k < 4; k++) {
                fspread = max(fspread, length((fv[k] - f) * luma_size));
                bspread = max(bspread, length((bv[k] - b) * luma_size));
            }
            if (fspread > BOUNDARY_PX)
                for (int k = 0; k < 4; k++)
                    consider(base, fv[k], 0.0);
            if (bspread > BOUNDARY_PX)
                for (int k = 0; k < 4; k++)
                    consider(base, -bv[k], 0.0);

            share = best_cost[1] < 1e8 ? exp(-(best_cost[1] - best_cost[0]) / SHARE) : 0.0;
            mismatch = max(cut, smoothstep(MISMATCH_LO, MISMATCH_HI, best_cost[0]));
        }

        vec4 result = mix(texture(f0_img[i], f0_uv(base - t * best_v[0], i)),
                          texture(f1_img[i], f1_uv(base + (1.0 - t) * best_v[0], i)), t);
        if (share > 0.02) {
            vec4 second = mix(texture(f0_img[i], f0_uv(base - t * best_v[1], i)),
                              texture(f1_img[i], f1_uv(base + (1.0 - t) * best_v[1], i)), t);
            result = (result + share * second) / (1.0 + share);
        }

        /* Where nothing matches, the two frames do not show the same thing:
         * a cut, or something uncovered. A blend would show both at once. */
        if (mismatch > 0.0) {
            vec4 near = t < 0.5 ? texture(f0_img[i], f0_uv(base, i))
                                : texture(f1_img[i], f1_uv(base, i));
            result = mix(result, near, mismatch);
        }

        imageStore(out_img[i], pos, result);
    }
}
