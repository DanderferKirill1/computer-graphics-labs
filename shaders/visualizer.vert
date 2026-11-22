#version 450

layout(location = 0) in vec3 in_position;

// Используем тот же Set 0 (Сцена), чтобы взять матрицу проекции и вида
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    // Остальные поля нам здесь не нужны, но они должны быть для совпадения структуры
    vec4 camera_position;
    vec4 directional_light_direction;
    vec4 directional_light_color;
    vec4 ambient_light;
    uint point_light_count;
    uint spot_light_count;
    float padding[2];
} scene;

// Push Constants для передачи матрицы модели и цвета кубика
layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 color;
} pc;

layout(location = 0) out vec3 frag_color;

void main() {
    frag_color = pc.color.rgb;
    gl_Position = scene.view_projection * pc.model * vec4(in_position, 1.0);
}