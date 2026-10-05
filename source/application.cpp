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

namespace application {

    struct Vertex {
        glm::vec3 position;
        glm::vec3 color;
    };

    struct UniformBufferObject {
        glm::mat4 mvp;
        glm::vec4 color_multiplier;
    };

    static VkBuffer vertex_buffer = VK_NULL_HANDLE;
    static VmaAllocation vertex_allocation = VK_NULL_HANDLE;

    static VkBuffer index_buffer = VK_NULL_HANDLE;
    static VmaAllocation index_allocation = VK_NULL_HANDLE;

    static constexpr int OBJECT_COUNT = 2;

    static VkBuffer uniform_buffers[OBJECT_COUNT] = {};
    static VmaAllocation uniform_allocations[OBJECT_COUNT] = {};
    static void* uniform_mapped[OBJECT_COUNT] = {};
    static VkDescriptorSet descriptor_sets[OBJECT_COUNT] = {};

    static VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
    static VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    static VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    static VkPipeline pipeline = VK_NULL_HANDLE;

    static bool use_perspective = true;

    struct ObjectState {
        glm::vec3 position{ 0.0f };
        glm::vec3 rotation{ 0.0f };
        glm::vec3 scale{ 1.0f };
        glm::vec3 color{ 1.0f };
        bool animate = false;
        float animation_speed = 1.0f;
        float animation_radius = 2.0f;
        float animation_time = 0.0f;
    };

    static ObjectState objects[OBJECT_COUNT];

    static std::vector<char> readFile(const std::string& filename) {
        std::ifstream file(filename, std::ios::ate | std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << filename << "\n";
            return {};
        }
        size_t file_size = (size_t)file.tellg();
        std::vector<char> buffer(file_size);
        file.seekg(0);
        file.read(buffer.data(), file_size);
        return buffer;
    }

    static VkShaderModule createShaderModule(VkDevice device, const std::vector<char>& code) {
        VkShaderModuleCreateInfo create_info{};
        create_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        create_info.codeSize = code.size();
        create_info.pCode = reinterpret_cast<const uint32_t*>(code.data());

        VkShaderModule module;
        if (vkCreateShaderModule(device, &create_info, nullptr, &module) != VK_SUCCESS) {
            std::cerr << "Failed to create shader module\n";
            return VK_NULL_HANDLE;
        }
        return module;
    }

    static bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
        VkBuffer& buffer, VmaAllocation& allocation,
        VmaAllocationInfo* allocation_info = nullptr) {
        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = size;
        buffer_info.usage = usage;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo alloc_info{};
        alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
        alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT;

        if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info, &alloc_info,
            &buffer, &allocation, allocation_info) != VK_SUCCESS) {
            std::cerr << "Failed to create buffer\n";
            return false;
        }
        return true;
    }

    bool initialize() {
        auto& context = graphics::internal::context;

        objects[0].position = glm::vec3(-1.5f, 0.0f, 0.0f);
        objects[1].position = glm::vec3(1.5f, 0.0f, 0.0f);

        // octahedron: 6 vertices, 8 triangular faces
        std::vector<Vertex> vertices = {
            {{ 1.0f,  0.0f,  0.0f}, {1.0f, 0.0f, 0.0f}},
            {{-1.0f,  0.0f,  0.0f}, {0.0f, 1.0f, 1.0f}},
            {{ 0.0f,  1.0f,  0.0f}, {0.0f, 1.0f, 0.0f}},
            {{ 0.0f, -1.0f,  0.0f}, {1.0f, 0.0f, 1.0f}},
            {{ 0.0f,  0.0f,  1.0f}, {0.0f, 0.0f, 1.0f}},
            {{ 0.0f,  0.0f, -1.0f}, {1.0f, 1.0f, 0.0f}},
        };

        std::vector<uint32_t> indices = {
            0, 2, 4, 4, 2, 1, 1, 2, 5, 5, 2, 0,
            0, 4, 3, 4, 1, 3, 1, 5, 3, 5, 0, 3,
        };

        VkDeviceSize vertex_buffer_size = sizeof(Vertex) * vertices.size();
        VmaAllocationInfo vertex_alloc_info{};
        if (!createBuffer(vertex_buffer_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            vertex_buffer, vertex_allocation, &vertex_alloc_info)) {
            return false;
        }
        memcpy(vertex_alloc_info.pMappedData, vertices.data(), vertex_buffer_size);

        VkDeviceSize index_buffer_size = sizeof(uint32_t) * indices.size();
        VmaAllocationInfo index_alloc_info{};
        if (!createBuffer(index_buffer_size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            index_buffer, index_allocation, &index_alloc_info)) {
            return false;
        }
        memcpy(index_alloc_info.pMappedData, indices.data(), index_buffer_size);

        for (int i = 0; i < OBJECT_COUNT; ++i) {
            VmaAllocationInfo info{};
            if (!createBuffer(sizeof(UniformBufferObject), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                uniform_buffers[i], uniform_allocations[i], &info)) {
                return false;
            }
            uniform_mapped[i] = info.pMappedData;
        }

        VkDescriptorSetLayoutBinding ubo_binding{};
        ubo_binding.binding = 0;
        ubo_binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        ubo_binding.descriptorCount = 1;
        ubo_binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo layout_info{};
        layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layout_info.bindingCount = 1;
        layout_info.pBindings = &ubo_binding;

        if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
            &descriptor_set_layout) != VK_SUCCESS) {
            std::cerr << "Failed to create descriptor set layout\n";
            return false;
        }

        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        pool_size.descriptorCount = OBJECT_COUNT;

        VkDescriptorPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &pool_size;
        pool_info.maxSets = OBJECT_COUNT;

        if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
            &descriptor_pool) != VK_SUCCESS) {
            std::cerr << "Failed to create descriptor pool\n";
            return false;
        }

        VkDescriptorSetLayout layouts[OBJECT_COUNT];
        for (int i = 0; i < OBJECT_COUNT; ++i) layouts[i] = descriptor_set_layout;

        VkDescriptorSetAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc_info.descriptorPool = descriptor_pool;
        alloc_info.descriptorSetCount = OBJECT_COUNT;
        alloc_info.pSetLayouts = layouts;

        if (vkAllocateDescriptorSets(context.device, &alloc_info, descriptor_sets) != VK_SUCCESS) {
            std::cerr << "Failed to allocate descriptor sets\n";
            return false;
        }

        for (int i = 0; i < OBJECT_COUNT; ++i) {
            VkDescriptorBufferInfo buffer_info{};
            buffer_info.buffer = uniform_buffers[i];
            buffer_info.offset = 0;
            buffer_info.range = sizeof(UniformBufferObject);

            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = descriptor_sets[i];
            write.dstBinding = 0;
            write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            write.descriptorCount = 1;
            write.pBufferInfo = &buffer_info;

            vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
        }

        VkPipelineLayoutCreateInfo pipeline_layout_info{};
        pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipeline_layout_info.setLayoutCount = 1;
        pipeline_layout_info.pSetLayouts = &descriptor_set_layout;

        if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
            &pipeline_layout) != VK_SUCCESS) {
            std::cerr << "Failed to create pipeline layout\n";
            return false;
        }

        auto vert_code = readFile("shaders/octahedron.vert.spv");
        auto frag_code = readFile("shaders/octahedron.frag.spv");

        if (vert_code.empty() || frag_code.empty()) {
            std::cerr << "Failed to read shader files. Run from project root!\n";
            return false;
        }

        VkShaderModule vert_module = createShaderModule(context.device, vert_code);
        VkShaderModule frag_module = createShaderModule(context.device, frag_code);
        if (vert_module == VK_NULL_HANDLE || frag_module == VK_NULL_HANDLE) return false;

        VkPipelineShaderStageCreateInfo shader_stages[2]{};
        shader_stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        shader_stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        shader_stages[0].module = vert_module;
        shader_stages[0].pName = "main";

        shader_stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        shader_stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        shader_stages[1].module = frag_module;
        shader_stages[1].pName = "main";

        VkVertexInputBindingDescription binding_desc{};
        binding_desc.binding = 0;
        binding_desc.stride = sizeof(Vertex);
        binding_desc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        VkVertexInputAttributeDescription attribute_descs[2]{};
        attribute_descs[0].binding = 0;
        attribute_descs[0].location = 0;
        attribute_descs[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        attribute_descs[0].offset = offsetof(Vertex, position);

        attribute_descs[1].binding = 0;
        attribute_descs[1].location = 1;
        attribute_descs[1].format = VK_FORMAT_R32G32B32_SFLOAT;
        attribute_descs[1].offset = offsetof(Vertex, color);

        VkPipelineVertexInputStateCreateInfo vertex_input_info{};
        vertex_input_info.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertex_input_info.vertexBindingDescriptionCount = 1;
        vertex_input_info.pVertexBindingDescriptions = &binding_desc;
        vertex_input_info.vertexAttributeDescriptionCount = 2;
        vertex_input_info.pVertexAttributeDescriptions = attribute_descs;

        VkPipelineInputAssemblyStateCreateInfo input_assembly{};
        input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo viewport_state{};
        viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewport_state.viewportCount = 1;
        viewport_state.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rasterizer{};
        rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
        rasterizer.lineWidth = 1.0f;
        rasterizer.cullMode = VK_CULL_MODE_NONE;
        rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo depth_stencil{};
        depth_stencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depth_stencil.depthTestEnable = VK_TRUE;
        depth_stencil.depthWriteEnable = VK_TRUE;
        depth_stencil.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState color_blend_attachment{};
        color_blend_attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo color_blending{};
        color_blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        color_blending.attachmentCount = 1;
        color_blending.pAttachments = &color_blend_attachment;

        VkDynamicState dynamic_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dynamic_state{};
        dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamic_state.dynamicStateCount = 2;
        dynamic_state.pDynamicStates = dynamic_states;

        VkGraphicsPipelineCreateInfo pipeline_info{};
        pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipeline_info.stageCount = 2;
        pipeline_info.pStages = shader_stages;
        pipeline_info.pVertexInputState = &vertex_input_info;
        pipeline_info.pInputAssemblyState = &input_assembly;
        pipeline_info.pViewportState = &viewport_state;
        pipeline_info.pRasterizationState = &rasterizer;
        pipeline_info.pMultisampleState = &multisampling;
        pipeline_info.pDepthStencilState = &depth_stencil;
        pipeline_info.pColorBlendState = &color_blending;
        pipeline_info.pDynamicState = &dynamic_state;
        pipeline_info.layout = pipeline_layout;
        pipeline_info.renderPass = context.render_pass;

        if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
            nullptr, &pipeline) != VK_SUCCESS) {
            std::cerr << "Failed to create graphics pipeline\n";
            return false;
        }

        vkDestroyShaderModule(context.device, vert_module, nullptr);
        vkDestroyShaderModule(context.device, frag_module, nullptr);

        return true;
    }

    void shutdown() {
        auto& context = graphics::internal::context;
        vkQueueWaitIdle(context.graphics_queue);

        vkDestroyPipeline(context.device, pipeline, nullptr);
        vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
        vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
        vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);

        for (int i = 0; i < OBJECT_COUNT; ++i) {
            vmaDestroyBuffer(context.allocator, uniform_buffers[i], uniform_allocations[i]);
        }

        vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
        vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
    }

    void update(double time) {
        (void)time;

        ImGui::Begin("Octahedron Controls");

        ImGui::Checkbox("Perspective projection", &use_perspective);
        ImGui::Separator();

        for (int i = 0; i < OBJECT_COUNT; ++i) {
            auto& obj = objects[i];
            ImGui::PushID(i);

            ImGui::Text("Object %d", i + 1);
            ImGui::SliderFloat3("Position", &obj.position.x, -5.0f, 5.0f);
            ImGui::SliderFloat3("Rotation", &obj.rotation.x, -180.0f, 180.0f);
            ImGui::SliderFloat3("Scale", &obj.scale.x, 0.1f, 3.0f);
            ImGui::ColorEdit3("Color multiplier", &obj.color.x);

            ImGui::Checkbox("Animate", &obj.animate);
            if (obj.animate) {
                ImGui::SliderFloat("Speed", &obj.animation_speed, 0.1f, 5.0f);
                ImGui::SliderFloat("Radius", &obj.animation_radius, 0.5f, 5.0f);
            }

            ImGui::Separator();
            ImGui::PopID();
        }

        if (ImGui::Button("Reset to defaults")) {
            use_perspective = true;
            objects[0] = {};
            objects[0].position = glm::vec3(-1.5f, 0.0f, 0.0f);
            objects[1] = {};
            objects[1].position = glm::vec3(1.5f, 0.0f, 0.0f);
        }

        ImGui::End();

        glm::mat4 view = glm::lookAt(
            glm::vec3(0.0f, 0.0f, 8.0f),
            glm::vec3(0.0f, 0.0f, 0.0f),
            glm::vec3(0.0f, 1.0f, 0.0f)
        );

        float aspect = (float)graphics::internal::context.swapchain_extent.width /
            (float)graphics::internal::context.swapchain_extent.height;

        glm::mat4 projection;
        if (use_perspective) {
            projection = glm::perspective(glm::radians(45.0f), aspect, 0.1f, 100.0f);
        }
        else {
            float ortho_size = 3.0f;
            projection = glm::ortho(-ortho_size * aspect, ortho_size * aspect,
                -ortho_size, ortho_size, 0.1f, 100.0f);
        }
        projection[1][1] *= -1.0f; // vulkan Y flip

        for (int i = 0; i < OBJECT_COUNT; ++i) {
            auto& obj = objects[i];

            if (obj.animate) {
                obj.animation_time += obj.animation_speed * 0.016f;
            }

            float anim_x = obj.animation_radius * std::sin(obj.animation_time);
            float anim_z = obj.animation_radius * (std::cos(obj.animation_time) - 1.0f);
            glm::vec3 anim_offset(anim_x, 0.0f, anim_z);
            float anim_rotation = obj.animation_time;

            glm::mat4 model = glm::mat4(1.0f);
            model = glm::translate(model, obj.position + anim_offset);

            glm::vec3 rot = glm::radians(obj.rotation);
            model = glm::rotate(model, rot.x, glm::vec3(1.0f, 0.0f, 0.0f));
            model = glm::rotate(model, rot.y + anim_rotation, glm::vec3(0.0f, 1.0f, 0.0f));
            model = glm::rotate(model, rot.z, glm::vec3(0.0f, 0.0f, 1.0f));
            model = glm::scale(model, obj.scale);

            UniformBufferObject ubo{};
            ubo.mvp = projection * view * model;
            ubo.color_multiplier = glm::vec4(obj.color, 1.0f);

            memcpy(uniform_mapped[i], &ubo, sizeof(ubo));
        }
    }

    void render(const graphics::internal::FrameData& fd) {
        auto& context = graphics::internal::context;

        vkResetCommandBuffer(fd.command_buffer, 0);

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(fd.command_buffer, &begin_info);

        VkRenderPassBeginInfo render_pass_info{};
        render_pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        render_pass_info.renderPass = context.render_pass;
        render_pass_info.framebuffer = fd.framebuffer;
        render_pass_info.renderArea.offset = { 0, 0 };
        render_pass_info.renderArea.extent = context.swapchain_extent;

        VkClearValue clear_values[2];
        clear_values[0].color = { {0.05f, 0.05f, 0.1f, 1.0f} };
        clear_values[1].depthStencil = { 1.0f, 0 };
        render_pass_info.clearValueCount = 2;
        render_pass_info.pClearValues = clear_values;

        vkCmdBeginRenderPass(fd.command_buffer, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

        VkViewport viewport{};
        viewport.width = (float)context.swapchain_extent.width;
        viewport.height = (float)context.swapchain_extent.height;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.extent = context.swapchain_extent;
        vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

        VkBuffer vertex_buffers[] = { vertex_buffer };
        VkDeviceSize offsets[] = { 0 };
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, vertex_buffers, offsets);
        vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);

        for (int i = 0; i < OBJECT_COUNT; ++i) {
            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                pipeline_layout, 0, 1, &descriptor_sets[i], 0, nullptr);
            vkCmdDrawIndexed(fd.command_buffer, 24, 1, 0, 0, 0);
        }

        vkCmdEndRenderPass(fd.command_buffer);
        vkEndCommandBuffer(fd.command_buffer);
    }

} // namespace application