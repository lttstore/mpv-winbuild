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
 *   aux[0]: whether there is an outline here that is gone from f1 (x), new in
 *           f1 (y) or either (z), and whether there is an outline at all (w)
 *   aux[1]: the same, as the share of the vectors around
 *   aux[2]: the forward flow in luma samples (xy)
 *   aux[3]: the backward flow in luma samples (xy)
 * and for the pair as a whole, in stats: the share of the outlines that are
 * both gone from f1 and new in f1 (x), and the share of the frame that has
 * outlines (y). */
layout (set = 0, binding = 4, rgba16f) uniform image2D aux[4];
layout (set = 0, binding = 5, rgba16f) uniform image2D stats;

#define FLOW_FIXED_POINT_SCALE (1.0 / 32.0)

/* There is an outline where luma varies by this much, and it is explained when
 * a flow or standing still leaves less than this of a difference. */
#define TEXTURED  0.04
#define EXPLAINED 0.04

/* How far around, in flow vectors, aux[1] looks. */
#define AROUND 4

/* The summary looks at every one in SUMMARY_STEP vectors each way. */
#define SUMMARY_STEP 4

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

void main()
{
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    ivec2 cells = imageSize(aux[0]);

    if (stage == 0) {
        if (any(greaterThanEqual(pos, cells)))
            return;

        /* A cell of the flow field covers grid x grid luma samples. */
        float grid = ceil(luma_size.x / float(cells.x) - 0.01);
        /* The middle of the cell, on a sample corner. */
        vec2 at = (vec2(pos) + 0.5) * grid;
        vec2 fwd = vec2(texelFetch(flow_fwd, pos, 0).xy) * FLOW_FIXED_POINT_SCALE;
        vec2 bwd = vec2(texelFetch(flow_bwd, pos, 0).xy) * FLOW_FIXED_POINT_SCALE;

        /* What standing still (x), the forward flow (y) and the backward flow
         * (z) leave of a difference: nine taps two samples apart, each the
         * mean of four samples. */
        vec3 left = vec3(0.0);
        vec2 lo = vec2(1.0), hi = vec2(0.0);
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                vec2 q = at + 2.0 * vec2(i, j);
                float a = luma0(q), b = luma1(q);
                left += vec3(abs(a - b), abs(a - luma1(q + fwd)), abs(b - luma0(q + bwd)));
                lo = min(lo, vec2(a, b));
                hi = max(hi, vec2(a, b));
            }
        }
        left /= 9.0;

        float outline = float(max(hi.x - lo.x, hi.y - lo.y) > TEXTURED);
        float gone    = outline * float(min(left.x, left.y) > EXPLAINED);
        float fresh   = outline * float(min(left.x, left.z) > EXPLAINED);

        imageStore(aux[0], pos, vec4(gone, fresh, max(gone, fresh), outline));
        imageStore(aux[2], pos, vec4(fwd, 0.0, 0.0));
        imageStore(aux[3], pos, vec4(bwd, 0.0, 0.0));
        return;
    }

    if (stage == 1) {
        if (any(greaterThanEqual(pos, cells)))
            return;

        vec4 sum = vec4(0.0);
        for (int j = -AROUND; j <= AROUND; j++)
            for (int i = -AROUND; i <= AROUND; i++)
                sum += imageLoad(aux[0], clamp(pos + ivec2(i, j), ivec2(0), cells - 1));
        imageStore(aux[1], pos, sum / float((2 * AROUND + 1) * (2 * AROUND + 1)));
        return;
    }

    if (pos != ivec2(0))
        return;

    float outlines = 0.0, both = 0.0, places = 0.0;
    for (int j = SUMMARY_STEP / 2; j < cells.y; j += SUMMARY_STEP) {
        for (int i = SUMMARY_STEP / 2; i < cells.x; i += SUMMARY_STEP) {
            vec4 here = imageLoad(aux[0], ivec2(i, j));
            outlines += here.w;
            both     += here.x * here.y;
            places   += 1.0;
        }
    }

    /* Fewer than a tenth of the frame having outlines counts as a tenth, so
     * that a few stray ones in a plain picture do not make a cut. */
    vec4 summary = vec4(both / max(outlines, 0.1 * places), outlines / places, 0.0, 0.0);
    for (int j = 0; j < imageSize(stats).y; j++)
        for (int i = 0; i < imageSize(stats).x; i++)
            imageStore(stats, ivec2(i, j), summary);
}
