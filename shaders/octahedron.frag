#version 450

layout(location = 0) in vec3 frag_color;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 mvp;
    vec4 color_multiplier;
} ubo;

layout(location = 0) out vec4 out_color;

void main() {
    out_color = vec4(frag_color * ubo.color_multiplier.rgb, 1.0);
}