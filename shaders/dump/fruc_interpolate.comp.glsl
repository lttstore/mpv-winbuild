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

layout (push_constant, scalar) uniform pushConstants {
    float t;
    int planes;
    vec4 luma_weights[4];
    vec2 plane_size[4];
};

/* Not an interpolation: writes the two flow fields out in place of the picture,
 * for reading them back from a screenshot. Each vector takes the 4x4 samples of
 * its grid cell in the first plane, one hexadecimal digit a sample: the rows are
 * forward x, forward y, backward x and backward y, most significant digit
 * first. A digit d is the code value 24 + 13 d, which survives the conversion to
 * RGB and back. Grid 4 only. */
void main()
{
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);

    if (all(lessThan(vec2(pos), plane_size[0]))) {
        ivec2 cell = min(pos / 4, textureSize(flow_fwd, 0) - 1);
        ivec2 at = pos % 4;
        ivec2 f = texelFetch(flow_fwd, cell, 0).xy;
        ivec2 b = texelFetch(flow_bwd, cell, 0).xy;
        int v = at.y == 0 ? f.x : at.y == 1 ? f.y : at.y == 2 ? b.x : b.y;
        int digit = ((v & 0xFFFF) >> (4 * (3 - at.x))) & 15;
        imageStore(out_img[0], pos, vec4((24.0 + 13.0 * float(digit)) / 255.0));
    }

    for (int i = 1; i < planes; i++)
        if (all(lessThan(vec2(pos), plane_size[i])))
            imageStore(out_img[i], pos, vec4(128.0 / 255.0));
}
