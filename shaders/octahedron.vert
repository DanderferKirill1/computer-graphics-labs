#version 450

// Входные данные из вершинного буфера
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

// Set 0: Данные сцены
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    vec4 camera_position;
    vec4 directional_light_direction;
    vec4 directional_light_color;
    vec4 ambient_light;
    uint point_light_count;
    uint spot_light_count;
    float padding[2];
} scene;

// Set 1: Данные модели
layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    mat4 normal_matrix;
    vec4 albedo;
    vec4 specular_color;
    float shininess;
    float padding[3];
} model;

// Передаем данные во фрагментный шейдер
layout(location = 0) out vec3 frag_pos;
layout(location = 1) out vec3 frag_normal;
layout(location = 2) out vec3 frag_color;
layout(location = 3) out vec3 frag_spec_color;
layout(location = 4) out float frag_shininess;
layout(location = 5) out vec3 frag_view_pos;
layout(location = 6) out vec3 frag_ambient;

layout(location=2) in vec2 uv;
layout(location=7) out vec2 texcoord;
void main() {
    texcoord=uv;
    // Переводим вершину в мировые координаты
    vec4 world_pos = model.model * vec4(in_position, 1.0);
    frag_pos = world_pos.xyz;
    
    // Правильно поворачиваем нормаль
    frag_normal = mat3(model.normal_matrix) * in_normal;
    
    frag_color = model.albedo.rgb;
    frag_spec_color = model.specular_color.rgb;
    frag_shininess = model.shininess;
    
    frag_view_pos = scene.camera_position.xyz;
    frag_ambient = scene.ambient_light.rgb * scene.ambient_light.w;

    // Итоговая позиция на экране
    gl_Position = scene.view_projection * world_pos;
}