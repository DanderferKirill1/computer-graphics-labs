#include "application.hpp"

#include <imgui.h>
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <fstream>
#include <vector>
#include <cstring>
#include <iostream>
#include <cmath>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace application {

    struct Vertex { glm::vec3 position; glm::vec3 normal; glm::vec2 uv; };
    struct VisualizerVertex { glm::vec3 position; };

    struct SceneUniforms {
        glm::mat4 view_projection;
        glm::vec4 camera_position;
        glm::vec4 directional_light_direction;
        glm::vec4 directional_light_color;
        glm::vec4 ambient_light;
        uint32_t point_light_count;
        uint32_t spot_light_count;
        float padding[2];
        glm::mat4 light_space_matrix;
        glm::mat4 spot_light_space_matrix;
    };

    struct ShadowUniforms { glm::mat4 shadow_projection; };

    struct ModelUniforms {
        glm::mat4 model;
        glm::mat4 normal_matrix;
        glm::vec4 albedo;
        glm::vec4 specular_color;
        float shininess;
        float padding[3];
    };

    struct PointLight { glm::vec4 position; glm::vec4 color; };
    struct SpotLight { glm::vec4 position; glm::vec4 direction; glm::vec4 color; float inner_angle; float outer_angle; float padding[2]; };

    struct PointLightData { glm::vec3 position = glm::vec3(2.0f, 2.0f, 2.0f); glm::vec3 color = glm::vec3(1.0f, 0.55f, 0.25f); float intensity = 15.0f; };
    struct SpotLightData { glm::vec3 position = glm::vec3(-2.0f, 4.0f, 1.0f); glm::vec3 direction = glm::vec3(0.25f, -1.0f, -0.15f); glm::vec3 color = glm::vec3(0.4f, 0.65f, 1.0f); float intensity = 25.0f; float inner_angle = 18.0f; float outer_angle = 30.0f; };

    struct ObjectState {
        glm::vec3 position{ 0.0f }; glm::vec3 rotation{ 0.0f }; glm::vec3 scale{ 1.0f };
        bool animate = false; float anim_time = 0.0f; float anim_speed = 1.0f; float anim_radius = 1.0f;
    };

    struct Texture { VkImage image = VK_NULL_HANDLE; VmaAllocation alloc = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; VkSampler sampler = VK_NULL_HANDLE; std::string name; };
    struct PushConsts { float time = 0.0f; int weird_sampling = 0; float padding[2]; };

    // --- Globals ---
    static VkBuffer scene_ubo_buffer = VK_NULL_HANDLE;
    static VmaAllocation scene_ubo_alloc = VK_NULL_HANDLE;
    static void* scene_ubo_mapped = nullptr;
    static VkBuffer point_lights_ssbo = VK_NULL_HANDLE;
    static VmaAllocation point_lights_alloc = VK_NULL_HANDLE;
    static void* point_lights_mapped = nullptr;
    static VkBuffer spot_lights_ssbo = VK_NULL_HANDLE;
    static VmaAllocation spot_lights_alloc = VK_NULL_HANDLE;
    static void* spot_lights_mapped = nullptr;

    static constexpr int MAX_MODELS = 16;
    static VkBuffer model_ubo_buffer = VK_NULL_HANDLE;
    static VmaAllocation model_ubo_alloc = VK_NULL_HANDLE;
    static void* model_ubo_mapped = nullptr;
    static VkDeviceSize model_ubo_stride = 0;

    static constexpr int OBJECT_COUNT = 2;
    static VkDescriptorSetLayout scene_layout = VK_NULL_HANDLE;
    static VkDescriptorSetLayout model_layout = VK_NULL_HANDLE;
    static VkDescriptorPool global_descriptor_pool = VK_NULL_HANDLE;
    static VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
    static VkDescriptorSet model_descriptor_set[OBJECT_COUNT];

    // --- SHADOW MAP VARIABLES ---
    constexpr uint32_t SHADOW_MAP_SIZE = 2048;

    static VkImage shadow_depth_image = VK_NULL_HANDLE;
    static VmaAllocation shadow_depth_alloc = VK_NULL_HANDLE;
    static VkImageView shadow_depth_view = VK_NULL_HANDLE;

    static VkImage spot_shadow_image = VK_NULL_HANDLE;
    static VmaAllocation spot_shadow_alloc = VK_NULL_HANDLE;
    static VkImageView spot_shadow_view = VK_NULL_HANDLE;

    static VkSampler shadow_sampler = VK_NULL_HANDLE;
    static VkPipeline shadow_pipeline = VK_NULL_HANDLE;
    static VkBuffer shadow_ubo_buffer = VK_NULL_HANDLE;
    static VmaAllocation shadow_ubo_alloc = VK_NULL_HANDLE;
    static void* shadow_ubo_mapped = nullptr;
    static VkDescriptorSet shadow_descriptor_set = VK_NULL_HANDLE;

    static VkBuffer vertex_buffer = VK_NULL_HANDLE;
    static VmaAllocation vertex_allocation = VK_NULL_HANDLE;
    static VkBuffer index_buffer = VK_NULL_HANDLE;
    static VmaAllocation index_allocation = VK_NULL_HANDLE;

    static std::vector<Texture> textures;
    static int selected_tex[OBJECT_COUNT] = { 0, 1 };
    static int black_tex_idx = -1;

    static VkBuffer cube_vbo = VK_NULL_HANDLE; static VmaAllocation cube_vbo_alloc = VK_NULL_HANDLE;
    static VkBuffer cube_ibo = VK_NULL_HANDLE; static VmaAllocation cube_ibo_alloc = VK_NULL_HANDLE;
    static VkBuffer line_vbo = VK_NULL_HANDLE; static VmaAllocation line_vbo_alloc = VK_NULL_HANDLE;
    static uint32_t line_vertex_count = 0;

    static VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    static VkPipelineLayout visualizer_pipeline_layout = VK_NULL_HANDLE;
    static VkPipeline pipeline = VK_NULL_HANDLE;
    static VkPipeline visualizer_pipeline = VK_NULL_HANDLE;
    static VkPipeline visualizer_line_pipeline = VK_NULL_HANDLE;

    // --- UI State & Animation ---
    static bool use_perspective = true;
    static float cam_distance = 8.0f; static float cam_yaw = 0.0f; static float cam_pitch = 15.0f; static float cam_fov = 45.0f;
    static glm::vec3 ambient_color = glm::vec3(0.1f);
    static glm::vec3 light_dir = glm::vec3(-0.5f, -1.0f, -0.5f);
    static glm::vec3 light_color = glm::vec3(1.0f);
    static float light_intensity = 1.0f;
    static glm::vec3 mat_albedo[OBJECT_COUNT] = { glm::vec3(1.0f), glm::vec3(1.0f) };
    static glm::vec3 mat_specular = glm::vec3(0.8f);
    static float mat_shininess = 64.0f;
    static bool use_weird_sampling = false;

    static float shadow_ortho_size = 10.0f;
    static float shadow_bias = 1.25f;
    static glm::mat4 global_spot_light_matrix = glm::mat4(1.0f); // Äëÿ òåíè ïðîæåêòîðà

    static ObjectState objects[OBJECT_COUNT];
    static std::vector<PointLightData> point_lights;
    static std::vector<SpotLightData> spot_lights;
    static bool show_visualizers = true;

    // --- Helpers ---
    static std::vector<char> readFile(const std::string& filename) {
        std::ifstream file(filename, std::ios::ate | std::ios::binary);
        if (!file.is_open()) return {};
        size_t file_size = (size_t)file.tellg(); std::vector<char> buffer(file_size);
        file.seekg(0); file.read(buffer.data(), file_size); return buffer;
    }

    static VkShaderModule createShaderModule(VkDevice device, const std::vector<char>& code) {
        VkShaderModuleCreateInfo create_info{}; create_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO; create_info.codeSize = code.size(); create_info.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule module; vkCreateShaderModule(device, &create_info, nullptr, &module); return module;
    }

    static bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer, VmaAllocation& allocation, VmaAllocationInfo* allocation_info = nullptr) {
        VkBufferCreateInfo buffer_info{}; buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; buffer_info.size = size; buffer_info.usage = usage; buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo alloc_info{}; alloc_info.usage = VMA_MEMORY_USAGE_AUTO; alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info, &alloc_info, &buffer, &allocation, allocation_info) != VK_SUCCESS) return false;
        return true;
    }

    static bool createVRAMBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data, VkBuffer& buffer, VmaAllocation& allocation) {
        VkBufferCreateInfo buffer_info{}; buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; buffer_info.size = size; buffer_info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT; buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo alloc_info{}; alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info, &alloc_info, &buffer, &allocation, nullptr) != VK_SUCCESS) return false;

        VkBuffer staging_buffer = VK_NULL_HANDLE; VmaAllocation staging_alloc = VK_NULL_HANDLE; VmaAllocationInfo staging_info{};
        if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging_buffer, staging_alloc, &staging_info)) return false;
        memcpy(staging_info.pMappedData, data, size);

        VkCommandPoolCreateInfo pool_info{}; pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; pool_info.queueFamilyIndex = graphics::internal::context.graphics_queue_index;
        VkCommandPool pool; vkCreateCommandPool(graphics::internal::context.device, &pool_info, nullptr, &pool);
        VkCommandBufferAllocateInfo cmd_info{}; cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cmd_info.commandPool = pool; cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cmd_info.commandBufferCount = 1;
        VkCommandBuffer cmd; vkAllocateCommandBuffers(graphics::internal::context.device, &cmd_info, &cmd);
        VkCommandBufferBeginInfo begin{}; begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &begin);

        VkBufferCopy copy_region{}; copy_region.size = size;
        vkCmdCopyBuffer(cmd, staging_buffer, buffer, 1, &copy_region);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo submit_info{}; submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; submit_info.commandBufferCount = 1; submit_info.pCommandBuffers = &cmd;
        vkQueueSubmit(graphics::internal::context.graphics_queue, 1, &submit_info, VK_NULL_HANDLE);
        vkQueueWaitIdle(graphics::internal::context.graphics_queue);

        vkDestroyCommandPool(graphics::internal::context.device, pool, nullptr);
        vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer, staging_alloc);
        return true;
    }

    static Texture createTexture(const std::string& path, const std::string& name) {
        Texture tex; tex.name = name;
        int tex_width = 1, tex_height = 1, tex_channels;
        stbi_uc* pixels = nullptr;
        std::vector<unsigned char> black_pixel = { 0, 0, 0, 255 };
        bool is_black = (path == "BLACK");
        if (!is_black) { stbi_set_flip_vertically_on_load(true); pixels = stbi_load(path.c_str(), &tex_width, &tex_height, &tex_channels, STBI_rgb_alpha); }
        if (!pixels) { tex_width = 1; tex_height = 1; pixels = black_pixel.data(); }
        VkDeviceSize image_size = tex_width * tex_height * 4;
        VkBuffer staging_buffer = VK_NULL_HANDLE; VmaAllocation staging_alloc = VK_NULL_HANDLE; VmaAllocationInfo staging_info{};
        if (!createBuffer(image_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging_buffer, staging_alloc, &staging_info)) return tex;
        memcpy(staging_info.pMappedData, pixels, image_size);
        if (!is_black && pixels != black_pixel.data()) stbi_image_free(pixels);

        VkImageCreateInfo img_info{}; img_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO; img_info.imageType = VK_IMAGE_TYPE_2D; img_info.extent = { (uint32_t)tex_width, (uint32_t)tex_height, 1 }; img_info.mipLevels = 1; img_info.arrayLayers = 1; img_info.format = VK_FORMAT_R8G8B8A8_SRGB; img_info.tiling = VK_IMAGE_TILING_OPTIMAL; img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; img_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT; img_info.samples = VK_SAMPLE_COUNT_1_BIT; img_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo img_alloc{}; img_alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        vmaCreateImage(graphics::internal::context.allocator, &img_info, &img_alloc, &tex.image, &tex.alloc, nullptr);

        VkCommandPoolCreateInfo pool_info{}; pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; pool_info.queueFamilyIndex = graphics::internal::context.graphics_queue_index;
        VkCommandPool pool; vkCreateCommandPool(graphics::internal::context.device, &pool_info, nullptr, &pool);
        VkCommandBufferAllocateInfo cmd_info{}; cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cmd_info.commandPool = pool; cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cmd_info.commandBufferCount = 1;
        VkCommandBuffer cmd; vkAllocateCommandBuffers(graphics::internal::context.device, &cmd_info, &cmd);
        VkCommandBufferBeginInfo begin{}; begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &begin);

        VkImageMemoryBarrier barrier{}; barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER; barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; barrier.image = tex.image; barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }; barrier.srcAccessMask = 0; barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

        VkBufferImageCopy region{}; region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }; region.imageExtent = { (uint32_t)tex_width, (uint32_t)tex_height, 1 };
        vkCmdCopyBufferToImage(cmd, staging_buffer, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        vkEndCommandBuffer(cmd); VkSubmitInfo submit{}; submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd;
        vkQueueSubmit(graphics::internal::context.graphics_queue, 1, &submit, VK_NULL_HANDLE); vkQueueWaitIdle(graphics::internal::context.graphics_queue);
        vkDestroyCommandPool(graphics::internal::context.device, pool, nullptr); vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer, staging_alloc);

        VkImageViewCreateInfo view_info{}; view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO; view_info.image = tex.image; view_info.viewType = VK_IMAGE_VIEW_TYPE_2D; view_info.format = VK_FORMAT_R8G8B8A8_SRGB; view_info.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCreateImageView(graphics::internal::context.device, &view_info, nullptr, &tex.view);

        VkSamplerCreateInfo sampler_info{}; sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO; sampler_info.magFilter = VK_FILTER_LINEAR; sampler_info.minFilter = VK_FILTER_LINEAR; sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT; sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT; sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT; sampler_info.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK; sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR; sampler_info.anisotropyEnable = VK_FALSE; sampler_info.maxAnisotropy = 1.0f;
        vkCreateSampler(graphics::internal::context.device, &sampler_info, nullptr, &tex.sampler);
        return tex;
    }

    VkPipeline createVisualizerPipelineInternal(VkDevice device, VkRenderPass render_pass, VkPipelineLayout layout, VkPrimitiveTopology topology) {
        auto vert = createShaderModule(device, readFile("shaders/visualizer.vert.spv"));
        auto frag = createShaderModule(device, readFile("shaders/visualizer.frag.spv"));
        VkPipelineShaderStageCreateInfo stages[2]{}; stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vert; stages[0].pName = "main"; stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = frag; stages[1].pName = "main";
        VkVertexInputBindingDescription binding{}; binding.binding = 0; binding.stride = sizeof(VisualizerVertex); binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        VkVertexInputAttributeDescription attr{}; attr.binding = 0; attr.location = 0; attr.format = VK_FORMAT_R32G32B32_SFLOAT; attr.offset = offsetof(VisualizerVertex, position);
        VkPipelineVertexInputStateCreateInfo vertex_input{}; vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO; vertex_input.vertexBindingDescriptionCount = 1; vertex_input.pVertexBindingDescriptions = &binding; vertex_input.vertexAttributeDescriptionCount = 1; vertex_input.pVertexAttributeDescriptions = &attr;
        VkPipelineInputAssemblyStateCreateInfo input_assembly{}; input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO; input_assembly.topology = topology; input_assembly.primitiveRestartEnable = VK_FALSE;
        VkPipelineViewportStateCreateInfo viewport{}; viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO; viewport.viewportCount = 1; viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rasterizer{}; rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO; rasterizer.polygonMode = VK_POLYGON_MODE_FILL; rasterizer.lineWidth = 2.0f; rasterizer.cullMode = VK_CULL_MODE_NONE;
        VkPipelineMultisampleStateCreateInfo multisampling{}; multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO; multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{}; depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO; depth.depthTestEnable = VK_TRUE; depth.depthWriteEnable = VK_TRUE; depth.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState blend{}; blend.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo blend_state{}; blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO; blend_state.attachmentCount = 1; blend_state.pAttachments = &blend;
        VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dynamic{}; dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO; dynamic.dynamicStateCount = 2; dynamic.pDynamicStates = dyn;
        VkGraphicsPipelineCreateInfo info{}; info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO; info.stageCount = 2; info.pStages = stages;
        info.pVertexInputState = &vertex_input; info.pInputAssemblyState = &input_assembly; info.pViewportState = &viewport; info.pRasterizationState = &rasterizer; info.pMultisampleState = &multisampling; info.pDepthStencilState = &depth; info.pColorBlendState = &blend_state; info.pDynamicState = &dynamic; info.layout = layout; info.renderPass = render_pass;
        VkPipeline p = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &p);
        vkDestroyShaderModule(device, vert, nullptr); vkDestroyShaderModule(device, frag, nullptr);
        return p;
    }

    bool initialize() {
        auto& context = graphics::internal::context;

        objects[0].position = glm::vec3(-2.5f, 0.0f, 0.0f);
        objects[1].position = glm::vec3(2.5f, 0.0f, 0.0f);

        // ÓÁÐÀÍÛ ÈÑÒÎ×ÍÈÊÈ ÑÂÅÒÀ ÏÎ ÓÌÎË×ÀÍÈÞ. Îíè ïîÿâÿòñÿ, êîãäà òû íàæìåøü êíîïêó.

        textures.push_back(createTexture("textures/albedo1.png", "Texture 1"));
        textures.push_back(createTexture("textures/albedo2.png", "Texture 2"));
        black_tex_idx = (int)textures.size();
        textures.push_back(createTexture("BLACK", "Black"));

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(context.physical_device, &props);
        VkDeviceSize min_align = props.limits.minUniformBufferOffsetAlignment;
        model_ubo_stride = (sizeof(ModelUniforms) + min_align - 1) & ~(min_align - 1);

        std::vector<Vertex> vertices = {
           {{ 1.0f,  0.0f,  0.0f}, { 1.0f,  0.0f,  0.0f}, {1.0f, 0.5f}},
           {{-1.0f,  0.0f,  0.0f}, {-1.0f,  0.0f,  0.0f}, {0.0f, 0.5f}},
           {{ 0.0f,  1.0f,  0.0f}, { 0.0f,  1.0f,  0.0f}, {0.5f, 1.0f}},
           {{ 0.0f, -1.0f,  0.0f}, { 0.0f, -1.0f,  0.0f}, {0.5f, 0.0f}},
           {{ 0.0f,  0.0f,  1.0f}, { 0.0f,  0.0f,  1.0f}, {0.5f, 0.5f}},
           {{ 0.0f,  0.0f, -1.0f}, { 0.0f,  0.0f, -1.0f}, {0.5f, 0.5f}},
           {{-10.0f, -1.5f, -10.0f}, { 0.0f,  1.0f,  0.0f}, {0.0f, 0.0f}}, // Ïîë
           {{ 10.0f, -1.5f, -10.0f}, { 0.0f,  1.0f,  0.0f}, {5.0f, 0.0f}},
           {{ 10.0f, -1.5f,  10.0f}, { 0.0f,  1.0f,  0.0f}, {5.0f, 5.0f}},
           {{-10.0f, -1.5f,  10.0f}, { 0.0f,  1.0f,  0.0f}, {0.0f, 5.0f}},
        };
        // ÈÑÏÐÀÂËÅÍÛ ÈÍÄÅÊÑÛ ÏÎËÀ (÷òîáû îí íå îòñåêàëñÿ Back-face culling èç-çà Y-flip)
        std::vector<uint32_t> indices = {
            0, 2, 4, 4, 2, 1, 1, 2, 5, 5, 2, 0, 0, 4, 3, 4, 1, 3, 1, 5, 3, 5, 0, 3,
            6, 9, 8, 6, 8, 7
        };

        if (!createVRAMBuffer(sizeof(Vertex) * vertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices.data(), vertex_buffer, vertex_allocation)) return false;
        if (!createVRAMBuffer(sizeof(uint32_t) * indices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices.data(), index_buffer, index_allocation)) return false;

        VmaAllocationInfo info{};
        std::vector<VisualizerVertex> cube_verts = { {{-1, -1, -1}}, {{ 1, -1, -1}}, {{ 1,  1, -1}}, {{-1,  1, -1}}, {{-1, -1,  1}}, {{ 1, -1,  1}}, {{ 1,  1,  1}}, {{-1,  1,  1}} };
        std::vector<uint32_t> cube_idx = { 0,1,2, 2,3,0, 4,5,6, 6,7,4, 0,4,7, 7,3,0, 1,5,6, 6,2,1, 3,7,6, 6,2,3, 0,4,5, 5,1,0 };
        createBuffer(sizeof(VisualizerVertex) * cube_verts.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, cube_vbo, cube_vbo_alloc, &info); memcpy(info.pMappedData, cube_verts.data(), sizeof(VisualizerVertex) * cube_verts.size());
        createBuffer(sizeof(uint32_t) * cube_idx.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, cube_ibo, cube_ibo_alloc, &info); memcpy(info.pMappedData, cube_idx.data(), sizeof(uint32_t) * cube_idx.size());

        std::vector<VisualizerVertex> cone_lines;
        float cone_length = 2.0f; float cone_radius = 0.5f; int segments = 16;
        for (int i = 0; i < segments; ++i) {
            float a0 = (float)i / segments * 2.0f * 3.14159265f; float a1 = (float)(i + 1) / segments * 2.0f * 3.14159265f;
            cone_lines.push_back({ {0.0f, 0.0f, 0.0f} }); cone_lines.push_back({ {cone_radius * cosf(a0), cone_radius * sinf(a0), cone_length} });
            cone_lines.push_back({ {cone_radius * cosf(a0), cone_radius * sinf(a0), cone_length} }); cone_lines.push_back({ {cone_radius * cosf(a1), cone_radius * sinf(a1), cone_length} });
        }
        line_vertex_count = (uint32_t)cone_lines.size();
        createBuffer(sizeof(VisualizerVertex) * cone_lines.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, line_vbo, line_vbo_alloc, &info); memcpy(info.pMappedData, cone_lines.data(), sizeof(VisualizerVertex) * cone_lines.size());

        VkImageCreateInfo shadow_img_info{};
        shadow_img_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO; shadow_img_info.imageType = VK_IMAGE_TYPE_2D; shadow_img_info.extent = { SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1 };
        shadow_img_info.mipLevels = 1; shadow_img_info.arrayLayers = 1; shadow_img_info.format = VK_FORMAT_D32_SFLOAT; shadow_img_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        shadow_img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; shadow_img_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        shadow_img_info.samples = VK_SAMPLE_COUNT_1_BIT; shadow_img_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo shadow_alloc_info{}; shadow_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

        vmaCreateImage(context.allocator, &shadow_img_info, &shadow_alloc_info, &shadow_depth_image, &shadow_depth_alloc, nullptr);
        vmaCreateImage(context.allocator, &shadow_img_info, &shadow_alloc_info, &spot_shadow_image, &spot_shadow_alloc, nullptr);

        VkImageViewCreateInfo shadow_view_info{}; shadow_view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO; shadow_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D; shadow_view_info.format = VK_FORMAT_D32_SFLOAT; shadow_view_info.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        shadow_view_info.image = shadow_depth_image;
        vkCreateImageView(context.device, &shadow_view_info, nullptr, &shadow_depth_view);
        shadow_view_info.image = spot_shadow_image;
        vkCreateImageView(context.device, &shadow_view_info, nullptr, &spot_shadow_view);

        VkSamplerCreateInfo shadow_sampler_info{};
        shadow_sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        shadow_sampler_info.magFilter = VK_FILTER_LINEAR; shadow_sampler_info.minFilter = VK_FILTER_LINEAR;
        shadow_sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER; shadow_sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER; shadow_sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        shadow_sampler_info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        shadow_sampler_info.compareEnable = VK_TRUE;
        shadow_sampler_info.compareOp = VK_COMPARE_OP_LESS;
        vkCreateSampler(context.device, &shadow_sampler_info, nullptr, &shadow_sampler);

        createBuffer(sizeof(ShadowUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, shadow_ubo_buffer, shadow_ubo_alloc, &info); shadow_ubo_mapped = info.pMappedData;

        VkDescriptorSetLayoutBinding scene_bindings[5]{};
        scene_bindings[0].binding = 0; scene_bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; scene_bindings[0].descriptorCount = 1; scene_bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        scene_bindings[1].binding = 1; scene_bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; scene_bindings[1].descriptorCount = 1; scene_bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        scene_bindings[2].binding = 2; scene_bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; scene_bindings[2].descriptorCount = 1; scene_bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        scene_bindings[3].binding = 3; scene_bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; scene_bindings[3].descriptorCount = 1; scene_bindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        scene_bindings[4].binding = 4; scene_bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; scene_bindings[4].descriptorCount = 1; scene_bindings[4].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo layout_info{}; layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO; layout_info.bindingCount = 5; layout_info.pBindings = scene_bindings;
        vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr, &scene_layout);

        VkDescriptorSetLayoutBinding model_bindings[4]{};
        model_bindings[0].binding = 0; model_bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; model_bindings[0].descriptorCount = 1; model_bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        model_bindings[1].binding = 1; model_bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; model_bindings[1].descriptorCount = 1; model_bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        model_bindings[2].binding = 2; model_bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; model_bindings[2].descriptorCount = 1; model_bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        model_bindings[3].binding = 3; model_bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; model_bindings[3].descriptorCount = 1; model_bindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        layout_info.bindingCount = 4; layout_info.pBindings = model_bindings;
        vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr, &model_layout);

        VkDescriptorPoolSize pool_sizes[4]{};
        pool_sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; pool_sizes[0].descriptorCount = 10;
        pool_sizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; pool_sizes[1].descriptorCount = 10;
        pool_sizes[2].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; pool_sizes[2].descriptorCount = 10;
        pool_sizes[3].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; pool_sizes[3].descriptorCount = 50;
        VkDescriptorPoolCreateInfo pool_info{}; pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO; pool_info.poolSizeCount = 4; pool_info.pPoolSizes = pool_sizes; pool_info.maxSets = 10;
        vkCreateDescriptorPool(context.device, &pool_info, nullptr, &global_descriptor_pool);

        VkDescriptorSetLayout layouts[] = { scene_layout, model_layout, model_layout, scene_layout };
        VkDescriptorSetAllocateInfo alloc_info{}; alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; alloc_info.descriptorPool = global_descriptor_pool; alloc_info.descriptorSetCount = 4; alloc_info.pSetLayouts = layouts;

        VkDescriptorSet allocated_sets[4];
        vkAllocateDescriptorSets(context.device, &alloc_info, allocated_sets);
        scene_descriptor_set = allocated_sets[0];
        for (int i = 0; i < OBJECT_COUNT; ++i) model_descriptor_set[i] = allocated_sets[i + 1];
        shadow_descriptor_set = allocated_sets[3];

        VkDeviceSize scene_ubo_size = (sizeof(SceneUniforms) + 0xf) & ~0xf;
        createBuffer(scene_ubo_size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, scene_ubo_buffer, scene_ubo_alloc, &info); scene_ubo_mapped = info.pMappedData;
        VkDeviceSize point_size = sizeof(PointLight) * 10; createBuffer(point_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, point_lights_ssbo, point_lights_alloc, &info); point_lights_mapped = info.pMappedData;
        VkDeviceSize spot_size = sizeof(SpotLight) * 10; createBuffer(spot_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spot_lights_ssbo, spot_lights_alloc, &info); spot_lights_mapped = info.pMappedData;
        VkDeviceSize model_ubo_size = model_ubo_stride * MAX_MODELS;
        createBuffer(model_ubo_size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, model_ubo_buffer, model_ubo_alloc, &info); model_ubo_mapped = info.pMappedData;

        VkDescriptorBufferInfo scene_info{ scene_ubo_buffer, 0, sizeof(SceneUniforms) };
        VkDescriptorBufferInfo p_buf_info{ point_lights_ssbo, 0, point_size };
        VkDescriptorBufferInfo s_buf_info{ spot_lights_ssbo, 0, spot_size };
        VkDescriptorImageInfo shadow_info{ shadow_sampler, shadow_depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo spot_shadow_info{ shadow_sampler, spot_shadow_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

        VkWriteDescriptorSet writes[5]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[0].dstSet = scene_descriptor_set; writes[0].dstBinding = 0; writes[0].descriptorCount = 1; writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[0].pBufferInfo = &scene_info;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[1].dstSet = scene_descriptor_set; writes[1].dstBinding = 1; writes[1].descriptorCount = 1; writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[1].pBufferInfo = &p_buf_info;
        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[2].dstSet = scene_descriptor_set; writes[2].dstBinding = 2; writes[2].descriptorCount = 1; writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[2].pBufferInfo = &s_buf_info;
        writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[3].dstSet = scene_descriptor_set; writes[3].dstBinding = 3; writes[3].descriptorCount = 1; writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[3].pImageInfo = &shadow_info;
        writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[4].dstSet = scene_descriptor_set; writes[4].dstBinding = 4; writes[4].descriptorCount = 1; writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[4].pImageInfo = &spot_shadow_info;
        vkUpdateDescriptorSets(context.device, 5, writes, 0, nullptr);

        VkDescriptorBufferInfo shadow_buf_info{ shadow_ubo_buffer, 0, sizeof(ShadowUniforms) };
        VkWriteDescriptorSet shadow_write{}; shadow_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; shadow_write.dstSet = shadow_descriptor_set; shadow_write.dstBinding = 0; shadow_write.descriptorCount = 1; shadow_write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; shadow_write.pBufferInfo = &shadow_buf_info;
        vkUpdateDescriptorSets(context.device, 1, &shadow_write, 0, nullptr);

        for (int i = 0; i < OBJECT_COUNT; ++i) {
            VkDescriptorBufferInfo model_info{ model_ubo_buffer, 0, sizeof(ModelUniforms) };
            VkDescriptorImageInfo albedo_info{ textures[selected_tex[i]].sampler, textures[selected_tex[i]].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo spec_info{ textures[black_tex_idx].sampler, textures[black_tex_idx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo emis_info{ textures[black_tex_idx].sampler, textures[black_tex_idx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

            VkWriteDescriptorSet m_writes[4]{};
            m_writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; m_writes[0].dstSet = model_descriptor_set[i]; m_writes[0].dstBinding = 0; m_writes[0].descriptorCount = 1; m_writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; m_writes[0].pBufferInfo = &model_info;
            m_writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; m_writes[1].dstSet = model_descriptor_set[i]; m_writes[1].dstBinding = 1; m_writes[1].descriptorCount = 1; m_writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; m_writes[1].pImageInfo = &albedo_info;
            m_writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; m_writes[2].dstSet = model_descriptor_set[i]; m_writes[2].dstBinding = 2; m_writes[2].descriptorCount = 1; m_writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; m_writes[2].pImageInfo = &spec_info;
            m_writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; m_writes[3].dstSet = model_descriptor_set[i]; m_writes[3].dstBinding = 3; m_writes[3].descriptorCount = 1; m_writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; m_writes[3].pImageInfo = &emis_info;
            vkUpdateDescriptorSets(context.device, 4, m_writes, 0, nullptr);
        }

        VkPushConstantRange main_push_range{}; main_push_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT; main_push_range.offset = 0; main_push_range.size = sizeof(PushConsts);
        VkPushConstantRange vis_push_range{}; vis_push_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT; vis_push_range.offset = 0; vis_push_range.size = sizeof(glm::mat4) + sizeof(glm::vec4);

        VkPipelineLayoutCreateInfo pl_info{}; pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; pl_info.setLayoutCount = 2; pl_info.pSetLayouts = layouts; pl_info.pushConstantRangeCount = 1; pl_info.pPushConstantRanges = &main_push_range;
        vkCreatePipelineLayout(context.device, &pl_info, nullptr, &pipeline_layout);

        VkPipelineLayoutCreateInfo vpl_info{}; vpl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; vpl_info.setLayoutCount = 1; vpl_info.pSetLayouts = &scene_layout; vpl_info.pushConstantRangeCount = 1; vpl_info.pPushConstantRanges = &vis_push_range;
        vkCreatePipelineLayout(context.device, &vpl_info, nullptr, &visualizer_pipeline_layout);

        // PIPELINE ÄËß ÒÅÍÅÉ
        auto shadow_vert = createShaderModule(context.device, readFile("shaders/shadowmapping.vert.spv"));
        VkPipelineShaderStageCreateInfo shadow_stage{}; shadow_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; shadow_stage.stage = VK_SHADER_STAGE_VERTEX_BIT; shadow_stage.module = shadow_vert; shadow_stage.pName = "main";
        VkVertexInputBindingDescription sb_desc{}; sb_desc.binding = 0; sb_desc.stride = sizeof(Vertex); sb_desc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        VkVertexInputAttributeDescription sa_desc[1]{}; sa_desc[0].binding = 0; sa_desc[0].location = 0; sa_desc[0].format = VK_FORMAT_R32G32B32_SFLOAT; sa_desc[0].offset = offsetof(Vertex, position);
        VkPipelineVertexInputStateCreateInfo sv_input{}; sv_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO; sv_input.vertexBindingDescriptionCount = 1; sv_input.pVertexBindingDescriptions = &sb_desc; sv_input.vertexAttributeDescriptionCount = 1; sv_input.pVertexAttributeDescriptions = sa_desc;
        VkPipelineInputAssemblyStateCreateInfo sia{}; sia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO; sia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo svp{}; svp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO; svp.viewportCount = 1; svp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo srs{}; srs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO; srs.polygonMode = VK_POLYGON_MODE_FILL; srs.cullMode = VK_CULL_MODE_BACK_BIT; srs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; srs.depthBiasEnable = VK_TRUE; srs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo sms{}; sms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO; sms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo sds{}; sds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO; sds.depthTestEnable = VK_TRUE; sds.depthWriteEnable = VK_TRUE; sds.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState scba{}; scba.colorWriteMask = 0;
        VkPipelineColorBlendStateCreateInfo scb{}; scb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO; scb.attachmentCount = 1; scb.pAttachments = &scba;
        VkDynamicState sdyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS };
        VkPipelineDynamicStateCreateInfo sdy{}; sdy.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO; sdy.dynamicStateCount = 3; sdy.pDynamicStates = sdyn;
        VkPipelineRenderingCreateInfoKHR shadow_format_info{}; shadow_format_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR; shadow_format_info.colorAttachmentCount = 0; shadow_format_info.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
        VkGraphicsPipelineCreateInfo shadow_p_info{}; shadow_p_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO; shadow_p_info.pNext = &shadow_format_info; shadow_p_info.stageCount = 1; shadow_p_info.pStages = &shadow_stage;
        shadow_p_info.pVertexInputState = &sv_input; shadow_p_info.pInputAssemblyState = &sia; shadow_p_info.pViewportState = &svp; shadow_p_info.pRasterizationState = &srs; shadow_p_info.pMultisampleState = &sms; shadow_p_info.pDepthStencilState = &sds; shadow_p_info.pColorBlendState = &scb; shadow_p_info.pDynamicState = &sdy; shadow_p_info.layout = pipeline_layout;
        vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &shadow_p_info, nullptr, &shadow_pipeline);
        vkDestroyShaderModule(context.device, shadow_vert, nullptr);

        // ÎÑÍÎÂÍÎÉ PIPELINE
        auto vert = createShaderModule(context.device, readFile("shaders/octahedron.vert.spv"));
        auto frag = createShaderModule(context.device, readFile("shaders/octahedron.frag.spv"));
        VkPipelineShaderStageCreateInfo stages[2]{}; stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vert; stages[0].pName = "main"; stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = frag; stages[1].pName = "main";
        VkVertexInputBindingDescription b_desc{}; b_desc.binding = 0; b_desc.stride = sizeof(Vertex); b_desc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        VkVertexInputAttributeDescription a_desc[3]{}; a_desc[0].binding = 0; a_desc[0].location = 0; a_desc[0].format = VK_FORMAT_R32G32B32_SFLOAT; a_desc[0].offset = offsetof(Vertex, position); a_desc[1].binding = 0; a_desc[1].location = 1; a_desc[1].format = VK_FORMAT_R32G32B32_SFLOAT; a_desc[1].offset = offsetof(Vertex, normal); a_desc[2].binding = 0; a_desc[2].location = 2; a_desc[2].format = VK_FORMAT_R32G32_SFLOAT; a_desc[2].offset = offsetof(Vertex, uv);
        VkPipelineVertexInputStateCreateInfo v_input{}; v_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO; v_input.vertexBindingDescriptionCount = 1; v_input.pVertexBindingDescriptions = &b_desc; v_input.vertexAttributeDescriptionCount = 3; v_input.pVertexAttributeDescriptions = a_desc;
        VkPipelineInputAssemblyStateCreateInfo ia{}; ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO; ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{}; vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO; vp.viewportCount = 1; vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{}; rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO; rs.polygonMode = VK_POLYGON_MODE_FILL; rs.lineWidth = 1.0f; rs.cullMode = VK_CULL_MODE_BACK_BIT; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        VkPipelineMultisampleStateCreateInfo ms{}; ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO; ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{}; ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO; ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{}; cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO; cb.attachmentCount = 1; cb.pAttachments = &cba;
        VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dy{}; dy.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO; dy.dynamicStateCount = 2; dy.pDynamicStates = dyn;
        VkGraphicsPipelineCreateInfo pipeline_create_info{}; pipeline_create_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO; pipeline_create_info.stageCount = 2; pipeline_create_info.pStages = stages; pipeline_create_info.pVertexInputState = &v_input; pipeline_create_info.pInputAssemblyState = &ia; pipeline_create_info.pViewportState = &vp; pipeline_create_info.pRasterizationState = &rs; pipeline_create_info.pMultisampleState = &ms; pipeline_create_info.pDepthStencilState = &ds; pipeline_create_info.pColorBlendState = &cb; pipeline_create_info.pDynamicState = &dy; pipeline_create_info.layout = pipeline_layout; pipeline_create_info.renderPass = context.render_pass;
        vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_create_info, nullptr, &pipeline);
        vkDestroyShaderModule(context.device, vert, nullptr); vkDestroyShaderModule(context.device, frag, nullptr);

        visualizer_pipeline = createVisualizerPipelineInternal(context.device, context.render_pass, visualizer_pipeline_layout, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        visualizer_line_pipeline = createVisualizerPipelineInternal(context.device, context.render_pass, visualizer_pipeline_layout, VK_PRIMITIVE_TOPOLOGY_LINE_LIST);

        return true;
    }

    void shutdown() {
        auto& context = graphics::internal::context;
        vkQueueWaitIdle(context.graphics_queue);
        for (auto& tex : textures) {
            if (tex.sampler) vkDestroySampler(context.device, tex.sampler, nullptr);
            if (tex.view) vkDestroyImageView(context.device, tex.view, nullptr);
            if (tex.image) vmaDestroyImage(context.allocator, tex.image, tex.alloc);
        }
        if (shadow_sampler) vkDestroySampler(context.device, shadow_sampler, nullptr);
        if (shadow_depth_view) vkDestroyImageView(context.device, shadow_depth_view, nullptr);
        if (shadow_depth_image) vmaDestroyImage(context.allocator, shadow_depth_image, shadow_depth_alloc);
        if (spot_shadow_view) vkDestroyImageView(context.device, spot_shadow_view, nullptr);
        if (spot_shadow_image) vmaDestroyImage(context.allocator, spot_shadow_image, spot_shadow_alloc);
        if (shadow_pipeline) vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
        if (visualizer_line_pipeline) vkDestroyPipeline(context.device, visualizer_line_pipeline, nullptr);
        if (visualizer_pipeline) vkDestroyPipeline(context.device, visualizer_pipeline, nullptr);
        if (pipeline) vkDestroyPipeline(context.device, pipeline, nullptr);
        if (visualizer_pipeline_layout) vkDestroyPipelineLayout(context.device, visualizer_pipeline_layout, nullptr);
        if (pipeline_layout) vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
        if (global_descriptor_pool) vkDestroyDescriptorPool(context.device, global_descriptor_pool, nullptr);
        if (scene_layout) vkDestroyDescriptorSetLayout(context.device, scene_layout, nullptr);
        if (model_layout) vkDestroyDescriptorSetLayout(context.device, model_layout, nullptr);
        if (line_vbo) vmaDestroyBuffer(context.allocator, line_vbo, line_vbo_alloc);
        if (cube_ibo) vmaDestroyBuffer(context.allocator, cube_ibo, cube_ibo_alloc);
        if (cube_vbo) vmaDestroyBuffer(context.allocator, cube_vbo, cube_vbo_alloc);
        if (model_ubo_buffer) vmaDestroyBuffer(context.allocator, model_ubo_buffer, model_ubo_alloc);
        if (shadow_ubo_buffer) vmaDestroyBuffer(context.allocator, shadow_ubo_buffer, shadow_ubo_alloc);
        if (spot_lights_ssbo) vmaDestroyBuffer(context.allocator, spot_lights_ssbo, spot_lights_alloc);
        if (point_lights_ssbo) vmaDestroyBuffer(context.allocator, point_lights_ssbo, point_lights_alloc);
        if (scene_ubo_buffer) vmaDestroyBuffer(context.allocator, scene_ubo_buffer, scene_ubo_alloc);
        if (index_buffer) vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
        if (vertex_buffer) vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
    }

    void update(double time) {
        static double prev_time = 0.0; float dt = (float)(time - prev_time); prev_time = time;

        ImGui::Begin("Controls");
        ImGui::Checkbox("Perspective", &use_perspective);
        ImGui::SliderFloat("Distance", &cam_distance, 1.0f, 20.0f); ImGui::SliderFloat("Yaw", &cam_yaw, -180.0f, 180.0f); ImGui::SliderFloat("Pitch", &cam_pitch, -89.0f, 89.0f); ImGui::SliderFloat("FOV", &cam_fov, 10.0f, 90.0f);
        ImGui::ColorEdit3("Ambient Color", &ambient_color.x); ImGui::Checkbox("Show Visualizers", &show_visualizers);

        ImGui::Separator(); ImGui::Text("Directional Light");
        ImGui::SliderFloat3("Dir Direction", &light_dir.x, -1.0f, 1.0f); ImGui::ColorEdit3("Dir Color", &light_color.x); ImGui::SliderFloat("Dir Intensity", &light_intensity, 0.0f, 5.0f);

        ImGui::Separator(); ImGui::Text("Shadow Settings");
        ImGui::SliderFloat("Ortho Size", &shadow_ortho_size, 1.0f, 30.0f);
        ImGui::SliderFloat("Depth Bias", &shadow_bias, 0.0f, 5.0f);

        ImGui::Separator(); ImGui::Text("Sampling");
        ImGui::Checkbox("Weird Sampling (Swirl)", &use_weird_sampling);

        const char* all_tex_items[] = { "Texture 1", "Texture 2", "Black" };
        for (int i = 0; i < OBJECT_COUNT; ++i) {
            auto& obj = objects[i];
            ImGui::PushID(i); ImGui::Separator(); ImGui::Text("Object %d", i + 1);
            if (ImGui::Combo("Albedo Tex", &selected_tex[i], all_tex_items, 3)) {
                VkDescriptorImageInfo albedo_info{ textures[selected_tex[i]].sampler, textures[selected_tex[i]].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
                VkWriteDescriptorSet write{}; write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; write.dstSet = model_descriptor_set[i]; write.dstBinding = 1; write.descriptorCount = 1; write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; write.pImageInfo = &albedo_info;
                vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
            }
            ImGui::ColorEdit3("Albedo Tint", &mat_albedo[i].x); ImGui::ColorEdit3("Specular Tint", &mat_specular.x);

            ImGui::SliderFloat3("Position", &obj.position.x, -5.0f, 5.0f); ImGui::SliderFloat3("Rotation", &obj.rotation.x, -180.0f, 180.0f); ImGui::SliderFloat3("Scale", &obj.scale.x, 0.1f, 3.0f);
            ImGui::Checkbox("Animate", &obj.animate);
            if (obj.animate) { ImGui::SliderFloat("Speed", &obj.anim_speed, 0.1f, 5.0f); ImGui::SliderFloat("Radius", &obj.anim_radius, 0.5f, 5.0f); }
            ImGui::PopID();
        }

        ImGui::Separator(); ImGui::Text("Point Lights");
        if (ImGui::Button("Add Point Light") && point_lights.size() < 10) point_lights.push_back({});
        for (size_t i = 0; i < point_lights.size(); ++i) {
            ImGui::PushID((int)i);
            ImGui::SliderFloat3("Pos", &point_lights[i].position.x, -10.0f, 10.0f);
            ImGui::ColorEdit3("Col", &point_lights[i].color.x);
            ImGui::SliderFloat("Int", &point_lights[i].intensity, 0.0f, 50.0f);
            if (ImGui::Button("Remove")) { point_lights.erase(point_lights.begin() + i); ImGui::PopID(); break; }
            ImGui::PopID();
        }

        ImGui::Separator(); ImGui::Text("Spot Lights");
        if (ImGui::Button("Add Spot Light") && spot_lights.size() < 10) spot_lights.push_back({});
        for (size_t i = 0; i < spot_lights.size(); ++i) {
            ImGui::PushID((int)i + 100);
            ImGui::SliderFloat3("Pos", &spot_lights[i].position.x, -10.0f, 10.0f);
            ImGui::SliderFloat3("Dir", &spot_lights[i].direction.x, -1.0f, 1.0f);
            ImGui::ColorEdit3("Col", &spot_lights[i].color.x);
            ImGui::SliderFloat("Int", &spot_lights[i].intensity, 0.0f, 100.0f);
            ImGui::SliderFloat("Inner", &spot_lights[i].inner_angle, 5.0f, 45.0f);
            ImGui::SliderFloat("Outer", &spot_lights[i].outer_angle, 5.0f, 45.0f);
            if (spot_lights[i].inner_angle > spot_lights[i].outer_angle) spot_lights[i].inner_angle = spot_lights[i].outer_angle;
            if (ImGui::Button("Remove")) { spot_lights.erase(spot_lights.begin() + i); ImGui::PopID(); break; }
            ImGui::PopID();
        }

        ImGui::Separator();
        if (ImGui::Button("Reset All")) {
            use_perspective = true; cam_distance = 8.0f; cam_yaw = 0.0f; cam_pitch = 15.0f; cam_fov = 45.0f;
            ambient_color = glm::vec3(0.1f); light_dir = glm::vec3(-0.5f, -1.0f, -0.5f); light_color = glm::vec3(1.0f); light_intensity = 1.0f;
            for (int i = 0; i < OBJECT_COUNT; ++i) { objects[i] = ObjectState{}; objects[i].anim_radius = 1.0f; objects[i].position.x = (i == 0) ? -2.5f : 2.5f; }
            point_lights.clear(); spot_lights.clear(); show_visualizers = true; use_weird_sampling = false;
            selected_tex[0] = 0; selected_tex[1] = 1;
            mat_albedo[0] = glm::vec3(1.0f); mat_albedo[1] = glm::vec3(1.0f); mat_specular = glm::vec3(0.8f);
        }
        ImGui::End();

        float yaw = glm::radians(cam_yaw); float pitch = glm::radians(cam_pitch);
        glm::vec3 cam_pos = glm::vec3(cam_distance * cos(pitch) * sin(yaw), cam_distance * sin(pitch), cam_distance * cos(pitch) * cos(yaw));
        glm::mat4 view = glm::lookAt(cam_pos, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        float aspect = (float)graphics::internal::context.swapchain_extent.width / (float)graphics::internal::context.swapchain_extent.height;
        glm::mat4 proj = use_perspective ? glm::perspective(glm::radians(cam_fov), aspect, 0.1f, 100.0f) : glm::ortho(-5.0f * aspect, 5.0f * aspect, -5.0f, 5.0f, 0.1f, 100.0f);
        proj[1][1] *= -1.0f;

        glm::vec3 sun_pos = -glm::normalize(light_dir) * 10.0f;
        glm::mat4 light_view = glm::lookAt(sun_pos, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        glm::mat4 light_proj = glm::ortho(-shadow_ortho_size, shadow_ortho_size, -shadow_ortho_size, shadow_ortho_size, 0.1f, 50.0f);
        light_proj[1][1] *= -1.0f;
        glm::mat4 light_space_matrix = light_proj * light_view;

        global_spot_light_matrix = glm::mat4(1.0f);
        if (!spot_lights.empty()) {
            glm::vec3 sl_pos = spot_lights[0].position;
            glm::vec3 sl_dir = glm::normalize(spot_lights[0].direction);
            glm::mat4 sl_proj = glm::perspective(glm::radians(spot_lights[0].outer_angle * 2.0f), 1.0f, 0.1f, 50.0f);
            sl_proj[1][1] *= -1.0f;
            glm::mat4 sl_view = glm::lookAt(sl_pos, sl_pos + sl_dir, glm::vec3(0.0f, 1.0f, 0.0f));
            global_spot_light_matrix = sl_proj * sl_view;
        }

        ShadowUniforms shadow_data{};
        shadow_data.shadow_projection = light_space_matrix;
        memcpy(shadow_ubo_mapped, &shadow_data, sizeof(shadow_data));

        SceneUniforms scene_data{};
        scene_data.view_projection = proj * view;
        scene_data.camera_position = glm::vec4(cam_pos, 1.0f);
        scene_data.directional_light_direction = glm::vec4(glm::normalize(light_dir), light_intensity);
        scene_data.directional_light_color = glm::vec4(light_color, 1.0f);
        scene_data.ambient_light = glm::vec4(ambient_color, 1.0f);
        scene_data.point_light_count = (uint32_t)point_lights.size();
        scene_data.spot_light_count = (uint32_t)spot_lights.size();
        scene_data.light_space_matrix = light_space_matrix;
        scene_data.spot_light_space_matrix = global_spot_light_matrix;
        memcpy(scene_ubo_mapped, &scene_data, sizeof(scene_data));

        PointLight* p_ptr = (PointLight*)point_lights_mapped;
        for (size_t i = 0; i < point_lights.size(); ++i) { p_ptr[i].position = glm::vec4(point_lights[i].position, point_lights[i].intensity); p_ptr[i].color = glm::vec4(point_lights[i].color, 1.0f); }
        SpotLight* s_ptr = (SpotLight*)spot_lights_mapped;
        for (size_t i = 0; i < spot_lights.size(); ++i) { s_ptr[i].position = glm::vec4(spot_lights[i].position, spot_lights[i].intensity); glm::vec3 dir = spot_lights[i].direction; if (glm::length(dir) < 0.001f) dir = glm::vec3(0.0f, -1.0f, 0.0f); s_ptr[i].direction = glm::vec4(glm::normalize(dir), 1.0f); s_ptr[i].color = glm::vec4(spot_lights[i].color, 1.0f); float inner = spot_lights[i].inner_angle; float outer = spot_lights[i].outer_angle; if (outer <= inner) outer = inner + 0.1f; s_ptr[i].inner_angle = glm::cos(glm::radians(inner)); s_ptr[i].outer_angle = glm::cos(glm::radians(outer)); }

        for (int i = 0; i < OBJECT_COUNT; ++i) {
            auto& obj = objects[i];
            if (obj.animate) obj.anim_time += obj.anim_speed * dt;
            float anim_x = obj.anim_radius * std::sin(obj.anim_time); float anim_z = obj.anim_radius * (std::cos(obj.anim_time) - 1.0f);
            glm::mat4 model = glm::translate(glm::mat4(1.0f), obj.position + glm::vec3(anim_x, 0.0f, anim_z));
            glm::vec3 rot = glm::radians(obj.rotation);
            model = glm::rotate(model, rot.x, glm::vec3(1.0f, 0.0f, 0.0f)); model = glm::rotate(model, rot.y + obj.anim_time, glm::vec3(0.0f, 1.0f, 0.0f)); model = glm::rotate(model, rot.z, glm::vec3(0.0f, 0.0f, 1.0f)); model = glm::scale(model, obj.scale);

            ModelUniforms model_data{};
            model_data.model = model; model_data.normal_matrix = glm::transpose(glm::inverse(model_data.model));
            model_data.albedo = glm::vec4(mat_albedo[i], 1.0f); model_data.specular_color = glm::vec4(mat_specular, 1.0f); model_data.shininess = mat_shininess;
            memcpy((char*)model_ubo_mapped + i * model_ubo_stride, &model_data, sizeof(model_data));
        }

        ModelUniforms floor_data{};
        floor_data.model = glm::mat4(1.0f);
        floor_data.normal_matrix = glm::mat4(1.0f);
        floor_data.albedo = glm::vec4(0.5f, 0.5f, 0.5f, 1.0f);
        floor_data.specular_color = glm::vec4(0.1f, 0.1f, 0.1f, 1.0f);
        floor_data.shininess = 16.0f;
        memcpy((char*)model_ubo_mapped + OBJECT_COUNT * model_ubo_stride, &floor_data, sizeof(floor_data));
    }

    void render(const graphics::internal::FrameData& fd) {
        auto& context = graphics::internal::context;

        vkResetCommandBuffer(fd.command_buffer, 0);
        VkCommandBufferBeginInfo begin_info{}; begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; vkBeginCommandBuffer(fd.command_buffer, &begin_info);

        VkBuffer v_bufs[] = { vertex_buffer }; VkDeviceSize offsets[] = { 0 };

        // --- ÔÀÇÀ 1.1: ÒÅÍÈ ÎÒ ÑÎËÍÖÀ ---
        VkImageMemoryBarrier shadow_barrier{};
        shadow_barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        shadow_barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        shadow_barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        shadow_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        shadow_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        shadow_barrier.image = shadow_depth_image;
        shadow_barrier.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        shadow_barrier.srcAccessMask = 0;
        shadow_barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        vkCmdPipelineBarrier(fd.command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0, 0, nullptr, 0, nullptr, 1, &shadow_barrier);

        VkRenderingAttachmentInfo depth_attachment{};
        depth_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        depth_attachment.imageView = shadow_depth_view;
        depth_attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth_attachment.clearValue.depthStencil = { 1.0f, 0 };

        VkRenderingInfo render_info{};
        render_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        render_info.renderArea = { {0, 0}, {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE} };
        render_info.layerCount = 1;
        render_info.colorAttachmentCount = 0;
        render_info.pDepthAttachment = &depth_attachment;

        vkCmdBeginRendering(fd.command_buffer, &render_info);

        VkViewport shadow_viewport{}; shadow_viewport.width = (float)SHADOW_MAP_SIZE; shadow_viewport.height = (float)SHADOW_MAP_SIZE; shadow_viewport.maxDepth = 1.0f;
        vkCmdSetViewport(fd.command_buffer, 0, 1, &shadow_viewport);
        VkRect2D shadow_scissor{}; shadow_scissor.extent = { SHADOW_MAP_SIZE, SHADOW_MAP_SIZE };
        vkCmdSetScissor(fd.command_buffer, 0, 1, &shadow_scissor);
        vkCmdSetDepthBias(fd.command_buffer, shadow_bias, 0.0f, 1.75f);

        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, v_bufs, offsets);
        vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &shadow_descriptor_set, 0, nullptr);

        for (int i = 0; i < OBJECT_COUNT; ++i) {
            uint32_t dynamic_offset = (uint32_t)(i * model_ubo_stride);
            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &model_descriptor_set[0], 1, &dynamic_offset);
            vkCmdDrawIndexed(fd.command_buffer, 24, 1, 0, 0, 0);
        }
        uint32_t floor_offset = (uint32_t)(OBJECT_COUNT * model_ubo_stride);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &model_descriptor_set[0], 1, &floor_offset);
        vkCmdDrawIndexed(fd.command_buffer, 6, 1, 24, 0, 0);

        vkCmdEndRendering(fd.command_buffer);

        shadow_barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        shadow_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        shadow_barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        shadow_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(fd.command_buffer, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &shadow_barrier);

        // --- ÔÀÇÀ 1.2: ÒÅÍÈ ÎÒ ÏÐÎÆÅÊÒÎÐÀ ---
        if (!spot_lights.empty()) {
            ShadowUniforms spot_shadow_data{};
            spot_shadow_data.shadow_projection = global_spot_light_matrix;
            memcpy(shadow_ubo_mapped, &spot_shadow_data, sizeof(spot_shadow_data));

            VkImageMemoryBarrier spot_barrier = shadow_barrier;
            spot_barrier.image = spot_shadow_image;
            spot_barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            spot_barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            vkCmdPipelineBarrier(fd.command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0, 0, nullptr, 0, nullptr, 1, &spot_barrier);

            VkRenderingAttachmentInfo spot_attachment = depth_attachment;
            spot_attachment.imageView = spot_shadow_view;
            VkRenderingInfo spot_info = render_info;
            spot_info.pDepthAttachment = &spot_attachment;

            vkCmdBeginRendering(fd.command_buffer, &spot_info);
            vkCmdSetViewport(fd.command_buffer, 0, 1, &shadow_viewport);
            vkCmdSetScissor(fd.command_buffer, 0, 1, &shadow_scissor);
            vkCmdSetDepthBias(fd.command_buffer, shadow_bias, 0.0f, 1.75f);

            vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, v_bufs, offsets);
            vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &shadow_descriptor_set, 0, nullptr);

            for (int i = 0; i < OBJECT_COUNT; ++i) {
                uint32_t dynamic_offset = (uint32_t)(i * model_ubo_stride);
                vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &model_descriptor_set[0], 1, &dynamic_offset);
                vkCmdDrawIndexed(fd.command_buffer, 24, 1, 0, 0, 0);
            }
            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &model_descriptor_set[0], 1, &floor_offset);
            vkCmdDrawIndexed(fd.command_buffer, 6, 1, 24, 0, 0);
            vkCmdEndRendering(fd.command_buffer);

            spot_barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            spot_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            spot_barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            spot_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(fd.command_buffer, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &spot_barrier);
        }

        // --- ÔÀÇÀ 2: ÎÑÍÎÂÍÀß ÑÖÅÍÀ ---
        VkRenderPassBeginInfo render_pass_info{}; render_pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO; render_pass_info.renderPass = context.render_pass; render_pass_info.framebuffer = fd.framebuffer; render_pass_info.renderArea.extent = context.swapchain_extent;
        VkClearValue clear_values[2]; clear_values[0].color = { {0.03f, 0.04f, 0.06f, 1.0f} }; clear_values[1].depthStencil = { 1.0f, 0 };
        render_pass_info.clearValueCount = 2; render_pass_info.pClearValues = clear_values;
        vkCmdBeginRenderPass(fd.command_buffer, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport viewport{}; viewport.width = (float)context.swapchain_extent.width; viewport.height = (float)context.swapchain_extent.height; viewport.maxDepth = 1.0f;
        vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
        VkRect2D scissor{}; scissor.extent = context.swapchain_extent; vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, v_bufs, offsets);
        vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);

        PushConsts pc; pc.time = (float)ImGui::GetTime(); pc.weird_sampling = use_weird_sampling ? 1 : 0;
        vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConsts), &pc);

        for (int i = 0; i < OBJECT_COUNT; ++i) {
            VkDescriptorSet sets[] = { scene_descriptor_set, model_descriptor_set[i] };
            uint32_t dynamic_offset = (uint32_t)(i * model_ubo_stride);
            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 2, sets, 1, &dynamic_offset);
            vkCmdDrawIndexed(fd.command_buffer, 24, 1, 0, 0, 0);
        }

        VkDescriptorSet floor_sets[] = { scene_descriptor_set, model_descriptor_set[1] };
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 2, floor_sets, 1, &floor_offset);
        vkCmdDrawIndexed(fd.command_buffer, 6, 1, 24, 0, 0);

        // --- ÂÈÇÓÀËÈÇÀÒÎÐÛ ---
        if (show_visualizers && visualizer_pipeline != VK_NULL_HANDLE) {
            struct VisPushConstants { glm::mat4 model; glm::vec4 color; } push_data;

            if (!point_lights.empty()) {
                vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, visualizer_pipeline);
                vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, visualizer_pipeline_layout, 0, 1, &scene_descriptor_set, 0, nullptr);

                VkBuffer cube_bufs[] = { cube_vbo };
                vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, cube_bufs, offsets);
                vkCmdBindIndexBuffer(fd.command_buffer, cube_ibo, 0, VK_INDEX_TYPE_UINT32);

                for (size_t j = 0; j < point_lights.size(); ++j) {
                    push_data.model = glm::translate(glm::mat4(1.0f), point_lights[j].position) * glm::scale(glm::mat4(1.0f), glm::vec3(0.15f));
                    push_data.color = glm::vec4(point_lights[j].color, 1.0f);
                    vkCmdPushConstants(fd.command_buffer, visualizer_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(VisPushConstants), &push_data);
                    vkCmdDrawIndexed(fd.command_buffer, 36, 1, 0, 0, 0);
                }
            }

            if (!spot_lights.empty() && visualizer_line_pipeline != VK_NULL_HANDLE) {
                vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, visualizer_pipeline);
                VkBuffer cube_bufs[] = { cube_vbo };
                vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, cube_bufs, offsets);
                vkCmdBindIndexBuffer(fd.command_buffer, cube_ibo, 0, VK_INDEX_TYPE_UINT32);

                for (size_t j = 0; j < spot_lights.size(); ++j) {
                    push_data.model = glm::translate(glm::mat4(1.0f), spot_lights[j].position) * glm::scale(glm::mat4(1.0f), glm::vec3(0.15f));
                    push_data.color = glm::vec4(spot_lights[j].color, 1.0f);
                    vkCmdPushConstants(fd.command_buffer, visualizer_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(VisPushConstants), &push_data);
                    vkCmdDrawIndexed(fd.command_buffer, 36, 1, 0, 0, 0);
                }

                vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, visualizer_line_pipeline);
                VkBuffer line_bufs[] = { line_vbo };
                vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, line_bufs, offsets);

                glm::vec3 default_dir(0.0f, 0.0f, 1.0f);
                for (size_t j = 0; j < spot_lights.size(); ++j) {
                    glm::vec3 dir = glm::normalize(spot_lights[j].direction);
                    glm::mat4 rot = glm::mat4(1.0f);
                    float dot = glm::dot(default_dir, dir);
                    if (dot < 0.9999f) {
                        float angle = acosf(glm::clamp(dot, -1.0f, 1.0f));
                        glm::vec3 axis = glm::cross(default_dir, dir);
                        if (glm::length(axis) > 0.0001f) {
                            axis = glm::normalize(axis);
                            rot = glm::rotate(glm::mat4(1.0f), angle, axis);
                        }
                    }
                    push_data.model = glm::translate(glm::mat4(1.0f), spot_lights[j].position) * rot;
                    push_data.color = glm::vec4(1.0f);
                    vkCmdPushConstants(fd.command_buffer, visualizer_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(VisPushConstants), &push_data);
                    vkCmdDraw(fd.command_buffer, line_vertex_count, 1, 0, 0);
                }
            }
        }

        vkCmdEndRenderPass(fd.command_buffer);
        vkEndCommandBuffer(fd.command_buffer);
    }

} // namespace application