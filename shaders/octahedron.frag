#version 450

// Входные данные из вершинного шейдера
layout(location = 0) in vec3 frag_pos;
layout(location = 1) in vec3 frag_normal;
layout(location = 2) in vec3 frag_color;
layout(location = 3) in vec3 frag_spec_color;
layout(location = 4) in float frag_shininess;
layout(location = 5) in vec3 frag_view_pos;
layout(location = 6) in vec3 frag_ambient;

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

// Структуры для источников света
struct PointLight {
    vec4 position; // xyz = позиция, w = интенсивность
    vec4 color;    // rgb = цвет
};

struct SpotLight {
    vec4 position;  // xyz = позиция, w = интенсивность
    vec4 direction; // xyz = направление
    vec4 color;     // rgb = цвет
    float inner_angle;
    float outer_angle;
    float padding[2];
};

// Storage Buffers (массивы источников света)
layout(std430, set = 0, binding = 1) buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) buffer SpotLights {
    SpotLight spot_lights[];
};

layout(location = 0) out vec4 out_color;

// Функция расчета Блинн-Фонга
layout(location=7) in vec2 texcoord;
layout(set=1,binding=1) uniform sampler2D albedoMap;
layout(set=1,binding=2) uniform sampler2D specularMap;
layout(set=1,binding=3) uniform sampler2D emissiveMap;
layout(push_constant) uniform Effect {float time; int enabled;} effect;
vec3 calculate_blinn_phong(vec3 light_dir, vec3 light_color, vec3 normal, vec3 view_dir, vec3 base_color) {
    // Диффузная (материальная) составляющая
    float diff = max(dot(normal, light_dir), 0.0);
    vec3 diffuse = diff * light_color * base_color;

    // Зеркальная (блик) составляющая
    vec3 halfway_dir = normalize(light_dir + view_dir);
    float spec = pow(max(dot(normal, halfway_dir), 0.0), frag_shininess);
    vec3 specular = spec * light_color * frag_spec_color * texture(specularMap,texcoord).rgb;

    return diffuse + specular;
}

void main() {
    vec3 normal = normalize(frag_normal);
    vec3 view_dir = normalize(frag_view_pos - frag_pos);
    
    // Базовый фоновый свет
    vec3 base=texture(albedoMap,texcoord).rgb;
    if(effect.enabled!=0){
        vec2 shift=vec2(sin(effect.time),cos(effect.time))*0.15;
        base=mix(base,texture(albedoMap,texcoord*2.0+shift).rgb,0.4);
        base*=0.85+0.15*cos(effect.time+vec3(0,2,4));
    }
    base*=frag_color;
    vec3 result=frag_ambient*base;

    // 1. Направленный свет (Directional Light)
    vec3 dir_light_vec = normalize(-scene.directional_light_direction.xyz);
    vec3 dir_col = scene.directional_light_color.rgb * scene.directional_light_direction.w;
    result += calculate_blinn_phong(dir_light_vec, dir_col, normal, view_dir, base);

    // 2. Точечные источники (Point Lights)
    for (uint i = 0; i < scene.point_light_count; ++i) {
        vec3 light_vec = point_lights[i].position.xyz - frag_pos;
        float dist = length(light_vec);
        vec3 light_dir = normalize(light_vec);
        
        // Закон обратных квадратов (затухание)
        float attenuation = 1.0 / (dist * dist);
        vec3 light_col = point_lights[i].color.rgb * point_lights[i].position.w * attenuation;
        
        result += calculate_blinn_phong(light_dir, light_col, normal, view_dir, base);
    }

    // 3. Прожекторы (Spot Lights)
    for (uint i = 0; i < scene.spot_light_count; ++i) {
        vec3 light_vec = spot_lights[i].position.xyz - frag_pos;
        float dist = length(light_vec);
        vec3 light_dir = normalize(light_vec);
        
        // Затухание по обратным квадратам
        float attenuation = 1.0 / (dist * dist);
        
        // Мягкие края (Inner и Outer углы)
        float theta = dot(light_dir, normalize(-spot_lights[i].direction.xyz));
        float epsilon = spot_lights[i].inner_angle - spot_lights[i].outer_angle;
        float intensity = clamp((theta - spot_lights[i].outer_angle) / epsilon, 0.0, 1.0);
        
        vec3 light_col = spot_lights[i].color.rgb * spot_lights[i].position.w * attenuation * intensity;
        
        result += calculate_blinn_phong(light_dir, light_col, normal, view_dir, base);
    }

    // Гамма-коррекция (делает картинку яркой и сочной)
    result += texture(emissiveMap,texcoord).rgb;
    result = pow(result, vec3(1.0 / 2.2));
    
    out_color = vec4(result, 1.0);
}