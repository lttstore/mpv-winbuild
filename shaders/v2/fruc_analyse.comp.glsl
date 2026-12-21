/*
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

#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require

layout (local_size_x_id = 253, local_size_y_id = 254, local_size_z_id = 255) in;

layout (set = 0, binding = 0) uniform sampler2D f0_img[];
layout (set = 0, binding = 1) uniform sampler2D f1_img[];

/* Forward (f0 -> f1) and backward (f1 -> f0) flow fields, as raw S10.5 integers. */
layout (set = 0, binding = 2) uniform isampler2D flow_fwd;
layout (set = 0, binding = 3) uniform isampler2D flow_bwd;

/* What this pass leaves for the interpolation, one texel per flow vector:
 *   aux[0]: forward flow in luma samples (xy), the luma difference it leaves
 *           between the two frames (z), and how far the backward flow at its
 *           far end is from leading back (w, luma samples)
 *   aux[1]: the same for the backward flow
 *   aux[2]: the luma difference standing still leaves (x), and how much
 *           the two frames vary there (y)
 * and for the pair as a whole, in stats (0, 0): the share of the textured
 * places that neither flow nor standing still explains (x), and the share of
 * places that are textured (y). */
layout (set = 0, binding = 4, rgba16f) uniform image2D aux[4];
layout (set = 0, binding = 5, rgba16f) uniform image2D stats;

#define FLOW_FIXED_POINT_SCALE (1.0 / 32.0)

/* A place is textured when luma varies by this much around it, and explained
 * when a hypothesis leaves less than this of a difference. */
#define TEXTURED  0.04
#define EXPLAINED 0.04

/* The places the summary looks at. */
#define SUMMARY_W 32
#define SUMMARY_H 18

layout (push_constant, scalar) uniform pushConstants {
    int stage;
    int planes;
    vec4 luma_weights[4]; /* per-plane RGB->Y weights, matching the grayscale pass */
    vec2 plane_size[4];   /* visible extent of each plane */
};

#define luma_size (plane_size[0])

vec2 f0_uv(vec2 p, int i) { return p * (plane_size[i] / vec2(textureSize(f0_img[i], 0))); }
vec2 f1_uv(vec2 p, int i) { return p * (plane_size[i] / vec2(textureSize(f1_img[i], 0))); }

/* The weighted luma the grayscale pass feeds the flow engine, at a position in
 * luma samples. */
float luma0(vec2 at)
{
    vec2 p = at / luma_size;
    float l = 0.0;
    for (int q = 0; q < planes; q++)
        if (luma_weights[q] != vec4(0.0))
            l += dot(texture(f0_img[q], f0_uv(p, q)), luma_weights[q]);
    return l;
}

float luma1(vec2 at)
{
    vec2 p = at / luma_size;
    float l = 0.0;
    for (int q = 0; q < planes; q++)
        if (luma_weights[q] != vec4(0.0))
            l += dot(texture(f1_img[q], f1_uv(p, q)), luma_weights[q]);
    return l;
}

/* Flow in luma samples at a position in luma samples. */
vec2 flow(isampler2D field, vec2 at, float grid)
{
    ivec2 cell = clamp(ivec2(floor(at / grid)), ivec2(0), textureSize(field, 0) - 1);
    return vec2(texelFetch(field, cell, 0).xy) * FLOW_FIXED_POINT_SCALE;
}

/* Around a position: the difference standing still leaves (x), the forward
 * flow leaves (y) and the backward flow leaves (z), and how much luma varies
 * (w). Nine taps two samples apart, each the mean of four samples. */
vec4 differences(vec2 at, vec2 fwd, vec2 bwd)
{
    vec3 sum = vec3(0.0);
    vec2 lo = vec2(1.0), hi = vec2(0.0);
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 q = at + 2.0 * vec2(i, j);
            float a = luma0(q), b = luma1(q);
            sum += vec3(abs(a - b), abs(a - luma1(q + fwd)), abs(b - luma0(q + bwd)));
            lo = min(lo, vec2(a, b));
            hi = max(hi, vec2(a, b));
        }
    }
    return vec4(sum / 9.0, max(hi.x - lo.x, hi.y - lo.y));
}

void main()
{
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    ivec2 cells = imageSize(aux[0]);
    float grid = ceil(luma_size.x / float(cells.x) - 0.01);

    if (stage == 0) {
        if (any(greaterThanEqual(pos, cells)))
            return;

        /* The middle of the cell, on a sample corner. */
        vec2 at = (vec2(pos) + 0.5) * grid;
        vec2 fwd = flow(flow_fwd, at, grid);
        vec2 bwd = flow(flow_bwd, at, grid);
        vec4 d = differences(at, fwd, bwd);

        imageStore(aux[0], pos, vec4(fwd, d.y, length(fwd + flow(flow_bwd, at + fwd, grid))));
        imageStore(aux[1], pos, vec4(bwd, d.z, length(bwd + flow(flow_fwd, at + bwd, grid))));
        imageStore(aux[2], pos, vec4(d.x, d.w, 0.0, 0.0));
        return;
    }

    if (stage == 1)
        return;

    if (pos != ivec2(0))
        return;

    float textured = 0.0, unexplained = 0.0;
    for (int j = 0; j < SUMMARY_H; j++) {
        for (int i = 0; i < SUMMARY_W; i++) {
            /* Not at the very border, where motion leaves the frame. */
            vec2 at = luma_size * (0.04 + 0.92 * (vec2(i, j) + 0.5) / vec2(SUMMARY_W, SUMMARY_H));
            at = floor(at) + 0.5 * mod(grid, 2.0);
            vec4 d = differences(at, flow(flow_fwd, at, grid), flow(flow_bwd, at, grid));
            if (d.w > TEXTURED) {
                textured += 1.0;
                /* What f0 shows is gone from f1, and what f1 shows was not in f0. */
                if (min(d.x, d.y) > EXPLAINED && min(d.x, d.z) > EXPLAINED)
                    unexplained += 1.0;
            }
        }
    }

    float places = float(SUMMARY_W * SUMMARY_H);
    for (int j = 0; j < imageSize(stats).y; j++)
        for (int i = 0; i < imageSize(stats).x; i++)
            imageStore(stats, ivec2(i, j), vec4(unexplained / max(textured, 1.0), textured / places, 0.0, 0.0));
}
