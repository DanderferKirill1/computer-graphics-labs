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

	// --- Structures ---
	struct Vertex {
		glm::vec3 position;
		glm::vec3 normal;
        glm::vec2 uv;
	};

	struct VisualizerVertex {
		glm::vec3 position;
	};

	struct SceneUniforms {
		glm::mat4 view_projection;
		glm::vec4 camera_position;
		glm::vec4 directional_light_direction;
		glm::vec4 directional_light_color;
		glm::vec4 ambient_light;
		uint32_t point_light_count;
		uint32_t spot_light_count;
		float padding[2];
	};

	struct ModelUniforms {
		glm::mat4 model;
		glm::mat4 normal_matrix;
		glm::vec4 albedo;
		glm::vec4 specular_color;
		float shininess;
		float padding[3];
	};

	struct PointLight {
		glm::vec4 position;
		glm::vec4 color;
	};

	struct SpotLight {
		glm::vec4 position;
		glm::vec4 direction;
		glm::vec4 color;
		float inner_angle;
		float outer_angle;
		float padding[2];
	};

	struct PointLightData {
		glm::vec3 position = glm::vec3(2.0f, 2.0f, 2.0f);
		glm::vec3 color = glm::vec3(1.0f, 0.55f, 0.25f);
		float intensity = 15.0f;
	};

	struct SpotLightData {
		glm::vec3 position = glm::vec3(-2.0f, 4.0f, 1.0f);
		glm::vec3 direction = glm::vec3(0.25f, -1.0f, -0.15f);
		glm::vec3 color = glm::vec3(0.4f, 0.65f, 1.0f);
		float intensity = 25.0f;
		float inner_angle = 18.0f;
		float outer_angle = 30.0f;
	};

	struct ObjectState {
		glm::vec3 position{ 0.0f };
		glm::vec3 rotation{ 0.0f };
		glm::vec3 scale{ 1.0f };
		bool animate = false;
		float anim_time = 0.0f;
		float anim_speed = 1.0f;
		float anim_radius = 1.0f;
	};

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

	static constexpr int OBJECT_COUNT = 2;

	static VkBuffer model_ubo_buffer;
	static VmaAllocation model_ubo_alloc;
	static void* model_ubo_mapped;

	static VkDescriptorSetLayout scene_layout = VK_NULL_HANDLE;
	static VkDescriptorSetLayout model_layout = VK_NULL_HANDLE;
	static VkDescriptorPool global_descriptor_pool = VK_NULL_HANDLE;
	static VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
	static VkDescriptorSet model_descriptor_set[OBJECT_COUNT];

	static VkBuffer vertex_buffer = VK_NULL_HANDLE;
	static VmaAllocation vertex_allocation = VK_NULL_HANDLE;
	static VkBuffer index_buffer = VK_NULL_HANDLE;
	static VmaAllocation index_allocation = VK_NULL_HANDLE;

	// Визуализаторы
	static VkBuffer cube_vbo = VK_NULL_HANDLE;
	static VmaAllocation cube_vbo_alloc = VK_NULL_HANDLE;
	static VkBuffer cube_ibo = VK_NULL_HANDLE;
	static VmaAllocation cube_ibo_alloc = VK_NULL_HANDLE;

	static VkBuffer line_vbo = VK_NULL_HANDLE;
	static VmaAllocation line_vbo_alloc = VK_NULL_HANDLE;
	static uint32_t line_vertex_count = 0;

	static VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
	static VkPipelineLayout visualizer_pipeline_layout = VK_NULL_HANDLE;
	static VkPipeline pipeline = VK_NULL_HANDLE;
	static VkPipeline visualizer_pipeline = VK_NULL_HANDLE;
	static VkPipeline visualizer_line_pipeline = VK_NULL_HANDLE;

	// --- UI State & Animation ---
	static bool use_perspective = true;
	static float cam_distance = 8.0f;
	static float cam_yaw = 0.0f;
	static float cam_pitch = 15.0f;
	static float cam_fov = 45.0f;

	static glm::vec3 ambient_color = glm::vec3(0.08f);
	static glm::vec3 light_dir = glm::vec3(-0.5f, -1.0f, -0.5f);
	static glm::vec3 light_color = glm::vec3(1.0f);
	static float light_intensity = 1.0f;

	static glm::vec3 mat_albedo[OBJECT_COUNT] = {
		glm::vec3(1),
		glm::vec3(1)
	};
	static glm::vec3 mat_specular = glm::vec3(0.8f);
	static float mat_shininess = 64.0f;

	static ObjectState objects[OBJECT_COUNT];

	static std::vector<PointLightData> point_lights;
	static std::vector<SpotLightData> spot_lights;
	static bool show_visualizers = true;

	// --- Helpers ---
	static std::vector<char> readFile(const std::string& filename) {
		std::ifstream file(filename, std::ios::ate | std::ios::binary);
		if (!file.is_open()) return {};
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
		vkCreateShaderModule(device, &create_info, nullptr, &module);
		return module;
	}

	static bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer, VmaAllocation& allocation, VmaAllocationInfo* allocation_info = nullptr) {
		VkBufferCreateInfo buffer_info{};
		buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		buffer_info.size = size;
		buffer_info.usage = usage;
		buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo alloc_info{};
		alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
		alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

		if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info, &alloc_info, &buffer, &allocation, allocation_info) != VK_SUCCESS) return false;
		return true;
	}

}
// Geometry and images share a synchronous startup transfer path.
#include "upload.inl"
namespace application {
static uint32_t modelStride;
static int materialIndex[2]={0,1};
static bool animatedSampling=true;
static float effectTime;
struct Effect { float time; int enabled; };
	VkPipeline createVisualizerPipelineInternal(VkDevice device, VkRenderPass render_pass, VkPipelineLayout layout, VkPrimitiveTopology topology) {
		auto vert = createShaderModule(device, readFile("shaders/visualizer.vert.spv"));
		auto frag = createShaderModule(device, readFile("shaders/visualizer.frag.spv"));

		VkPipelineShaderStageCreateInfo stages[2]{};
		stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vert; stages[0].pName = "main";
		stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = frag; stages[1].pName = "main";

		VkVertexInputBindingDescription binding{}; binding.binding = 0; binding.stride = sizeof(VisualizerVertex); binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
		VkVertexInputAttributeDescription attr{}; attr.binding = 0; attr.location = 0; attr.format = VK_FORMAT_R32G32B32_SFLOAT; attr.offset = offsetof(VisualizerVertex, position);

		VkPipelineVertexInputStateCreateInfo vertex_input{};
		vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
		vertex_input.vertexBindingDescriptionCount = 1; vertex_input.pVertexBindingDescriptions = &binding;
		vertex_input.vertexAttributeDescriptionCount = 1; vertex_input.pVertexAttributeDescriptions = &attr;

		VkPipelineInputAssemblyStateCreateInfo input_assembly{};
		input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
		input_assembly.topology = topology;
		input_assembly.primitiveRestartEnable = VK_FALSE;

		VkPipelineViewportStateCreateInfo viewport{}; viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO; viewport.viewportCount = 1; viewport.scissorCount = 1;
		VkPipelineRasterizationStateCreateInfo rasterizer{}; rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO; rasterizer.polygonMode = VK_POLYGON_MODE_FILL; rasterizer.lineWidth = 2.0f; rasterizer.cullMode = VK_CULL_MODE_NONE;
		VkPipelineMultisampleStateCreateInfo multisampling{}; multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO; multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
		VkPipelineDepthStencilStateCreateInfo depth{}; depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO; depth.depthTestEnable = VK_TRUE; depth.depthWriteEnable = VK_TRUE; depth.depthCompareOp = VK_COMPARE_OP_LESS;
		VkPipelineColorBlendAttachmentState blend{}; blend.colorWriteMask = 0xf;
		VkPipelineColorBlendStateCreateInfo blend_state{}; blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO; blend_state.attachmentCount = 1; blend_state.pAttachments = &blend;
		VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dynamic{}; dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO; dynamic.dynamicStateCount = 2; dynamic.pDynamicStates = dyn;

		VkGraphicsPipelineCreateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
		info.stageCount = 2; info.pStages = stages;
		info.pVertexInputState = &vertex_input; info.pInputAssemblyState = &input_assembly; info.pViewportState = &viewport;
		info.pRasterizationState = &rasterizer; info.pMultisampleState = &multisampling; info.pDepthStencilState = &depth;
		info.pColorBlendState = &blend_state; info.pDynamicState = &dynamic;
		info.layout = layout; info.renderPass = render_pass;

		VkPipeline p = VK_NULL_HANDLE;
		vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &p);
		vkDestroyShaderModule(device, vert, nullptr); vkDestroyShaderModule(device, frag, nullptr);
		return p;
	}

	bool initialize() {
		auto& context = graphics::internal::context;

		// Задаем начальные позиции для объектов (чтобы они не стояли друг на друге)
		objects[0].position = glm::vec3(-2.5f, 0.0f, 0.0f);
		objects[1].position = glm::vec3(2.5f, 0.0f, 0.0f);

		std::vector<Vertex> vertices = {
		   {{ 1.0f,  0.0f,  0.0f}, { 1.0f,  0.0f,  0.0f}},
		   {{-1.0f,  0.0f,  0.0f}, {-1.0f,  0.0f,  0.0f}},
		   {{ 0.0f,  1.0f,  0.0f}, { 0.0f,  1.0f,  0.0f}},
		   {{ 0.0f, -1.0f,  0.0f}, { 0.0f, -1.0f,  0.0f}},
		   {{ 0.0f,  0.0f,  1.0f}, { 0.0f,  0.0f,  1.0f}},
		   {{ 0.0f,  0.0f, -1.0f}, { 0.0f,  0.0f, -1.0f}},
		};
		std::vector<uint32_t> indices = { 0, 2, 4, 4, 2, 1, 1, 2, 5, 5, 2, 0, 0, 4, 3, 4, 1, 3, 1, 5, 3, 5, 0, 3 };

        const glm::vec2 uv[3]={{0,0},{0.5f,1},{1,0}};
        std::vector<Vertex> faces;
        for (size_t j=0;j<indices.size();++j) {
            Vertex vertex=vertices[indices[j]];
            vertex.uv=uv[j%3];
            faces.push_back(vertex);
            indices[j]=uint32_t(j);
        }
        vertices.swap(faces);
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.queueFamilyIndex=context.graphics_queue_index;
        checkUpload(vkCreateCommandPool(context.device,&pool,nullptr,&uploadPool));
        const char* paths[]={"textures/circuit.png","textures/ceramic.png","textures/metal.png","textures/glow.png","textures/black.png"};
        for(int j=0;j<5;++j) loadTexture(textures[j],paths[j],j==2?VK_FORMAT_R8G8B8A8_UNORM:VK_FORMAT_R8G8B8A8_SRGB);
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter=si.minFilter=VK_FILTER_LINEAR;
        checkUpload(vkCreateSampler(context.device,&si,nullptr,&sampler));
		VmaAllocationInfo info{};
		uploadMesh(vertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer, vertex_allocation);
		uploadMesh(indices, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer, index_allocation);

		// Кубики для точечного света
		std::vector<VisualizerVertex> cube_verts = {
			{{-1, -1, -1}}, {{ 1, -1, -1}}, {{ 1,  1, -1}}, {{-1,  1, -1}},
			{{-1, -1,  1}}, {{ 1, -1,  1}}, {{ 1,  1,  1}}, {{-1,  1,  1}}
		};
		std::vector<uint32_t> cube_idx = { 0,1,2, 2,3,0, 4,5,6, 6,7,4, 0,4,7, 7,3,0, 1,5,6, 6,2,1, 3,7,6, 6,2,3, 0,4,5, 5,1,0 };
		uploadMesh(cube_verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, cube_vbo, cube_vbo_alloc);
		uploadMesh(cube_idx, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, cube_ibo, cube_ibo_alloc);

		// Линии для конуса прожектора
		std::vector<VisualizerVertex> cone_lines;
		float cone_length = 2.0f;
		float cone_radius = 0.5f;
		int segments = 16;
		for (int i = 0; i < segments; ++i) {
			float a0 = (float)i / segments * 2.0f * 3.14159265f;
			float a1 = (float)(i + 1) / segments * 2.0f * 3.14159265f;
			cone_lines.push_back({ {0.0f, 0.0f, 0.0f} });
			cone_lines.push_back({ {cone_radius * cosf(a0), cone_radius * sinf(a0), cone_length} });
			cone_lines.push_back({ {cone_radius * cosf(a0), cone_radius * sinf(a0), cone_length} });
			cone_lines.push_back({ {cone_radius * cosf(a1), cone_radius * sinf(a1), cone_length} });
		}
		line_vertex_count = (uint32_t)cone_lines.size();
		uploadMesh(cone_lines, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, line_vbo, line_vbo_alloc);

		VkDescriptorSetLayoutBinding scene_bindings[3]{};
		scene_bindings[0].binding = 0; scene_bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; scene_bindings[0].descriptorCount = 1; scene_bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
		scene_bindings[1].binding = 1; scene_bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; scene_bindings[1].descriptorCount = 1; scene_bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
		scene_bindings[2].binding = 2; scene_bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; scene_bindings[2].descriptorCount = 1; scene_bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

		VkDescriptorSetLayoutCreateInfo layout_info{}; layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO; layout_info.bindingCount = 3; layout_info.pBindings = scene_bindings;
		vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr, &scene_layout);

		VkDescriptorSetLayoutBinding bindings[4]{};
        bindings[0]={0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1,VK_SHADER_STAGE_VERTEX_BIT,nullptr};
        for(uint32_t j=1;j<=3;++j) bindings[j]={j,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
        layout_info.bindingCount=4;
        layout_info.pBindings=bindings;
		vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr, &model_layout);

		VkDescriptorPoolSize pool_sizes[4]{}; pool_sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; pool_sizes[0].descriptorCount = 10; pool_sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; pool_sizes[1].descriptorCount = 10;
		VkDescriptorPoolCreateInfo pool_info{}; pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO; pool_sizes[2]={VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,2}; pool_sizes[3]={VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,6}; pool_info.poolSizeCount = 4; pool_info.pPoolSizes = pool_sizes; pool_info.maxSets = 10;
		vkCreateDescriptorPool(context.device, &pool_info, nullptr, &global_descriptor_pool);

		VkDescriptorSetLayout layouts[] = { scene_layout, model_layout, model_layout };
		VkDescriptorSetAllocateInfo alloc_info{}; alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; alloc_info.descriptorPool = global_descriptor_pool; alloc_info.descriptorSetCount = 1 + OBJECT_COUNT; alloc_info.pSetLayouts = layouts;

		VkDescriptorSet allocated_sets[1 + OBJECT_COUNT];
		vkAllocateDescriptorSets(context.device, &alloc_info, allocated_sets);

		scene_descriptor_set = allocated_sets[0];
		for (int i = 0; i < OBJECT_COUNT; ++i) model_descriptor_set[i] = allocated_sets[i + 1];

		VkDeviceSize scene_ubo_size = (sizeof(SceneUniforms) + 0xf) & ~0xf;
		createBuffer(scene_ubo_size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, scene_ubo_buffer, scene_ubo_alloc, &info); scene_ubo_mapped = info.pMappedData;
		VkDeviceSize point_size = sizeof(PointLight) * 10; createBuffer(point_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, point_lights_ssbo, point_lights_alloc, &info); point_lights_mapped = info.pMappedData;
		VkDeviceSize spot_size = sizeof(SpotLight) * 10; createBuffer(spot_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spot_lights_ssbo, spot_lights_alloc, &info); spot_lights_mapped = info.pMappedData;

		VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(context.physical_device,&props);
        auto alignment=props.limits.minUniformBufferOffsetAlignment;
        modelStride=uint32_t((sizeof(ModelUniforms)+alignment-1)/alignment*alignment);
        if (!createBuffer(modelStride*OBJECT_COUNT,VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,model_ubo_buffer,model_ubo_alloc,&info)) return false;
        model_ubo_mapped=info.pMappedData;

		VkDescriptorBufferInfo scene_info{ scene_ubo_buffer, 0, sizeof(SceneUniforms) };
		VkDescriptorBufferInfo p_buf_info{ point_lights_ssbo, 0, point_size };
		VkDescriptorBufferInfo s_buf_info{ spot_lights_ssbo, 0, spot_size };
		VkWriteDescriptorSet writes[3]{};
		writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[0].dstSet = scene_descriptor_set; writes[0].dstBinding = 0; writes[0].descriptorCount = 1; writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[0].pBufferInfo = &scene_info;
		writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[1].dstSet = scene_descriptor_set; writes[1].dstBinding = 1; writes[1].descriptorCount = 1; writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[1].pBufferInfo = &p_buf_info;
		writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[2].dstSet = scene_descriptor_set; writes[2].dstBinding = 2; writes[2].descriptorCount = 1; writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[2].pBufferInfo = &s_buf_info;
		vkUpdateDescriptorSets(context.device, 3, writes, 0, nullptr);

		for (int i = 0; i < OBJECT_COUNT; ++i) {
			VkDescriptorBufferInfo model_info{ model_ubo_buffer, 0, sizeof(ModelUniforms) };
			VkWriteDescriptorSet m_write{}; m_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; m_write.dstSet = model_descriptor_set[i]; m_write.dstBinding = 0; m_write.descriptorCount = 1; m_write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; m_write.pBufferInfo = &model_info;
			const int maps[3]={i,i==0?2:4,i==0?3:4};
            for(uint32_t j=0;j<3;++j){
                VkDescriptorImageInfo image{sampler,textures[maps[j]].view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                write.dstSet=m_write.dstSet;
                write.dstBinding=j+1;
                write.descriptorCount=1;
                write.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                write.pImageInfo=&image;
                vkUpdateDescriptorSets(context.device,1,&write,0,nullptr);
            }
            vkUpdateDescriptorSets(context.device, 1, &m_write, 0, nullptr);
		}

		VkPipelineLayoutCreateInfo pl_info{}; pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; pl_info.setLayoutCount = 2; pl_info.pSetLayouts = layouts;
		VkPushConstantRange effectRange{VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(Effect)};
        pl_info.pushConstantRangeCount=1; pl_info.pPushConstantRanges=&effectRange;
        vkCreatePipelineLayout(context.device, &pl_info, nullptr, &pipeline_layout);

		VkPushConstantRange push_range{};
		push_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
		push_range.offset = 0;
		push_range.size = sizeof(glm::mat4) + sizeof(glm::vec4);

		VkPipelineLayoutCreateInfo vpl_info{};
		vpl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		vpl_info.setLayoutCount = 1;
		vpl_info.pSetLayouts = &scene_layout;
		vpl_info.pushConstantRangeCount = 1;
		vpl_info.pPushConstantRanges = &push_range;
		vkCreatePipelineLayout(context.device, &vpl_info, nullptr, &visualizer_pipeline_layout);

		auto vert = createShaderModule(context.device, readFile("shaders/octahedron.vert.spv"));
		auto frag = createShaderModule(context.device, readFile("shaders/octahedron.frag.spv"));
		VkPipelineShaderStageCreateInfo stages[2]{};
		stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vert; stages[0].pName = "main";
		stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = frag; stages[1].pName = "main";

		VkVertexInputBindingDescription b_desc{}; b_desc.binding = 0; b_desc.stride = sizeof(Vertex); b_desc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
		VkVertexInputAttributeDescription a_desc[3]{};
		a_desc[0].binding = 0; a_desc[0].location = 0; a_desc[0].format = VK_FORMAT_R32G32B32_SFLOAT; a_desc[0].offset = offsetof(Vertex, position);
		a_desc[1].binding = 0; a_desc[1].location = 1; a_desc[1].format = VK_FORMAT_R32G32B32_SFLOAT; a_desc[1].offset = offsetof(Vertex, normal);

		a_desc[2]={2,0,VK_FORMAT_R32G32_SFLOAT,offsetof(Vertex,uv)};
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

		VkGraphicsPipelineCreateInfo pipeline_create_info{};
		pipeline_create_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO; pipeline_create_info.stageCount = 2; pipeline_create_info.pStages = stages;
		pipeline_create_info.pVertexInputState = &v_input; pipeline_create_info.pInputAssemblyState = &ia; pipeline_create_info.pViewportState = &vp;
		pipeline_create_info.pRasterizationState = &rs; pipeline_create_info.pMultisampleState = &ms; pipeline_create_info.pDepthStencilState = &ds;
		pipeline_create_info.pColorBlendState = &cb; pipeline_create_info.pDynamicState = &dy; pipeline_create_info.layout = pipeline_layout; pipeline_create_info.renderPass = context.render_pass;

		vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_create_info, nullptr, &pipeline);
		vkDestroyShaderModule(context.device, vert, nullptr); vkDestroyShaderModule(context.device, frag, nullptr);

		visualizer_pipeline = createVisualizerPipelineInternal(context.device, context.render_pass, visualizer_pipeline_layout, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
		visualizer_line_pipeline = createVisualizerPipelineInternal(context.device, context.render_pass, visualizer_pipeline_layout, VK_PRIMITIVE_TOPOLOGY_LINE_LIST);

		return true;
	}

	void shutdown() {
		auto& context = graphics::internal::context;
		vkQueueWaitIdle(context.graphics_queue);
        vkDestroyCommandPool(context.device,uploadPool,nullptr);
        vkDestroySampler(context.device,sampler,nullptr);
        for(auto& t:textures){
            vkDestroyImageView(context.device,t.view,nullptr);
            vmaDestroyImage(context.allocator,t.image,t.memory);
        }
		vkDestroyPipeline(context.device, visualizer_line_pipeline, nullptr);
		vkDestroyPipeline(context.device, visualizer_pipeline, nullptr);
		vkDestroyPipeline(context.device, pipeline, nullptr);
		vkDestroyPipelineLayout(context.device, visualizer_pipeline_layout, nullptr);
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		vkDestroyDescriptorPool(context.device, global_descriptor_pool, nullptr);
		vkDestroyDescriptorSetLayout(context.device, scene_layout, nullptr);
		vkDestroyDescriptorSetLayout(context.device, model_layout, nullptr);
		vmaDestroyBuffer(context.allocator, line_vbo, line_vbo_alloc);
		vmaDestroyBuffer(context.allocator, cube_ibo, cube_ibo_alloc);
		vmaDestroyBuffer(context.allocator, cube_vbo, cube_vbo_alloc);
		vmaDestroyBuffer(context.allocator, model_ubo_buffer, model_ubo_alloc);
		vmaDestroyBuffer(context.allocator, spot_lights_ssbo, spot_lights_alloc);
		vmaDestroyBuffer(context.allocator, point_lights_ssbo, point_lights_alloc);
		vmaDestroyBuffer(context.allocator, scene_ubo_buffer, scene_ubo_alloc);
		vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
		vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
	}

	void update(double time) {
		static double prev_time = 0.0;
		float dt = (float)(time - prev_time);
		prev_time = time;
        effectTime=float(time);

		ImGui::Begin("Controls");

		ImGui::Text("Camera & Ambient");
		ImGui::Checkbox("Perspective", &use_perspective);
		ImGui::SliderFloat("Distance", &cam_distance, 1.0f, 20.0f);
		ImGui::SliderFloat("Yaw", &cam_yaw, -180.0f, 180.0f);
		ImGui::SliderFloat("Pitch", &cam_pitch, -89.0f, 89.0f);
		ImGui::SliderFloat("FOV", &cam_fov, 10.0f, 90.0f);
		ImGui::ColorEdit3("Ambient Color", &ambient_color.x);
		ImGui::Checkbox("Show Visualizers", &show_visualizers);

		ImGui::Separator();
		ImGui::Text("Directional Light");
		ImGui::SliderFloat3("Dir Direction", &light_dir.x, -1.0f, 1.0f);
		ImGui::ColorEdit3("Dir Color", &light_color.x);
		ImGui::SliderFloat("Dir Intensity", &light_intensity, 0.0f, 5.0f);

		ImGui::Separator();
		ImGui::Text("Material");
		ImGui::ColorEdit3("Albedo 1", &mat_albedo[0].x);
		ImGui::ColorEdit3("Albedo 2", &mat_albedo[1].x);
		ImGui::ColorEdit3("Specular", &mat_specular.x);
		ImGui::SliderFloat("Shininess", &mat_shininess, 1.0f, 256.0f);

		for (int i = 0; i < OBJECT_COUNT; ++i) {
			auto& obj = objects[i];
			ImGui::PushID(i);
			ImGui::Separator();
			ImGui::Text("Object %d", i + 1);
            const char* choices[]={"Circuit","Ceramic"};
            ImGui::Combo("Texture",&materialIndex[i],choices,2);
            if(i==0) ImGui::Checkbox("Animated sampling",&animatedSampling);
			ImGui::SliderFloat3("Position", &obj.position.x, -5.0f, 5.0f);
			ImGui::SliderFloat3("Rotation", &obj.rotation.x, -180.0f, 180.0f);
			ImGui::SliderFloat3("Scale", &obj.scale.x, 0.1f, 3.0f);

			ImGui::Checkbox("Animate", &obj.animate);
			if (obj.animate) {
				ImGui::SliderFloat("Speed", &obj.anim_speed, 0.1f, 5.0f);
				ImGui::SliderFloat("Radius", &obj.anim_radius, 0.5f, 5.0f);
			}
			ImGui::PopID();
		}

		ImGui::Separator();
		ImGui::Text("Point Lights");
		if (ImGui::Button("Add Point Light") && point_lights.size() < 10) point_lights.push_back({});
		for (size_t i = 0; i < point_lights.size(); ++i) {
			ImGui::PushID((int)i);
			ImGui::SliderFloat3("Pos", &point_lights[i].position.x, -5.0f, 5.0f);
			ImGui::ColorEdit3("Col", &point_lights[i].color.x);
			ImGui::SliderFloat("Int", &point_lights[i].intensity, 0.0f, 50.0f);
			if (ImGui::Button("Remove")) { point_lights.erase(point_lights.begin() + i); ImGui::PopID(); break; }
			ImGui::PopID();
		}

		ImGui::Separator();
		ImGui::Text("Spot Lights");
		if (ImGui::Button("Add Spot Light") && spot_lights.size() < 10) spot_lights.push_back({});
		for (size_t i = 0; i < spot_lights.size(); ++i) {
			ImGui::PushID((int)i + 100);
			ImGui::SliderFloat3("Pos", &spot_lights[i].position.x, -5.0f, 5.0f);
			ImGui::SliderFloat3("Dir", &spot_lights[i].direction.x, -1.0f, 1.0f);
			ImGui::ColorEdit3("Col", &spot_lights[i].color.x);
			ImGui::SliderFloat("Int", &spot_lights[i].intensity, 0.0f, 50.0f);
			ImGui::SliderFloat("Inner", &spot_lights[i].inner_angle, 5.0f, 45.0f);
			ImGui::SliderFloat("Outer", &spot_lights[i].outer_angle, 5.0f, 45.0f);
			if (spot_lights[i].inner_angle > spot_lights[i].outer_angle) spot_lights[i].inner_angle = spot_lights[i].outer_angle;
			if (ImGui::Button("Remove")) { spot_lights.erase(spot_lights.begin() + i); ImGui::PopID(); break; }
			ImGui::PopID();
		}

		ImGui::Separator();
		if (ImGui::Button("Reset All")) {
            materialIndex[0]=0; materialIndex[1]=1; animatedSampling=true;
			use_perspective = true;
			cam_distance = 8.0f;
			cam_yaw = 0.0f;
			cam_pitch = 15.0f;
			cam_fov = 45.0f;

			ambient_color = glm::vec3(0.08f);
			light_dir = glm::vec3(-0.5f, -1.0f, -0.5f);
			light_color = glm::vec3(1.0f);
			light_intensity = 1.0f;

			mat_albedo[0] = glm::vec3(1);
			mat_albedo[1] = glm::vec3(1);
			mat_specular = glm::vec3(0.8f);
			mat_shininess = 64.0f;

			for (int i = 0; i < OBJECT_COUNT; ++i) {
				objects[i] = ObjectState{};
				objects[i].anim_radius = 1.0f;
			}
			// Возвращаем объекты на исходные разнесенные позиции
			objects[0].position = glm::vec3(-2.5f, 0.0f, 0.0f);
			objects[1].position = glm::vec3(2.5f, 0.0f, 0.0f);

			point_lights.clear();
			spot_lights.clear();
			show_visualizers = true;
		}

		ImGui::End();

		float yaw = glm::radians(cam_yaw);
		float pitch = glm::radians(cam_pitch);
		glm::vec3 cam_pos = glm::vec3(cam_distance * cos(pitch) * sin(yaw), cam_distance * sin(pitch), cam_distance * cos(pitch) * cos(yaw));
		glm::mat4 view = glm::lookAt(cam_pos, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
		float aspect = (float)graphics::internal::context.swapchain_extent.width / (float)graphics::internal::context.swapchain_extent.height;

		glm::mat4 proj;
		if (use_perspective) {
			proj = glm::perspective(glm::radians(cam_fov), aspect, 0.1f, 100.0f);
		}
		else {
			float ortho_size = 5.0f;
			proj = glm::ortho(-ortho_size * aspect, ortho_size * aspect, -ortho_size, ortho_size, 0.1f, 100.0f);
		}
		proj[1][1] *= -1.0f;

		SceneUniforms scene_data{};
		scene_data.view_projection = proj * view;
		scene_data.camera_position = glm::vec4(cam_pos, 1.0f);
		scene_data.directional_light_direction = glm::vec4(glm::normalize(light_dir), light_intensity);
		scene_data.directional_light_color = glm::vec4(light_color, 1.0f);
		scene_data.ambient_light = glm::vec4(ambient_color, 1.0f);
		scene_data.point_light_count = (uint32_t)point_lights.size();
		scene_data.spot_light_count = (uint32_t)spot_lights.size();
		memcpy(scene_ubo_mapped, &scene_data, sizeof(scene_data));

		PointLight* p_ptr = (PointLight*)point_lights_mapped;
		for (size_t i = 0; i < point_lights.size(); ++i) {
			p_ptr[i].position = glm::vec4(point_lights[i].position, point_lights[i].intensity);
			p_ptr[i].color = glm::vec4(point_lights[i].color, 1.0f);
		}
		SpotLight* s_ptr = (SpotLight*)spot_lights_mapped;
		for (size_t i = 0; i < spot_lights.size(); ++i) {
			s_ptr[i].position = glm::vec4(spot_lights[i].position, spot_lights[i].intensity);
			glm::vec3 dir = spot_lights[i].direction;
			if (glm::length(dir) < 0.001f) dir = glm::vec3(0.0f, -1.0f, 0.0f);
			s_ptr[i].direction = glm::vec4(glm::normalize(dir), 1.0f);
			s_ptr[i].color = glm::vec4(spot_lights[i].color, 1.0f);
			float inner = spot_lights[i].inner_angle;
			float outer = spot_lights[i].outer_angle;
			if (outer <= inner) outer = inner + 0.1f;
			s_ptr[i].inner_angle = glm::cos(glm::radians(inner));
			s_ptr[i].outer_angle = glm::cos(glm::radians(outer));
		}

		for (int i = 0; i < OBJECT_COUNT; ++i) {
			auto& obj = objects[i];

			if (obj.animate) {
				obj.anim_time += obj.anim_speed * dt;
			}

			float anim_x = obj.anim_radius * std::sin(obj.anim_time);
			float anim_z = obj.anim_radius * (std::cos(obj.anim_time) - 1.0f);
			glm::vec3 anim_offset(anim_x, 0.0f, anim_z);
			float anim_rotation = obj.anim_time;

			glm::mat4 model = glm::mat4(1.0f);

			// Убрали base_offset! Теперь объекты полностью независимы.
			model = glm::translate(model, obj.position + anim_offset);

			glm::vec3 rot = glm::radians(obj.rotation);
			model = glm::rotate(model, rot.x, glm::vec3(1.0f, 0.0f, 0.0f));
			model = glm::rotate(model, rot.y + anim_rotation, glm::vec3(0.0f, 1.0f, 0.0f));
			model = glm::rotate(model, rot.z, glm::vec3(0.0f, 0.0f, 1.0f));
			model = glm::scale(model, obj.scale);

			ModelUniforms model_data{};
			model_data.model = model;
			model_data.normal_matrix = glm::transpose(glm::inverse(model_data.model));
			model_data.albedo = glm::vec4(mat_albedo[i], 1.0f);
			model_data.specular_color = glm::vec4(mat_specular, 1.0f);
			model_data.shininess = mat_shininess;
			memcpy(static_cast<char*>(model_ubo_mapped)+i*modelStride, &model_data, sizeof(model_data));
		}
        for (auto allocation : {scene_ubo_alloc, model_ubo_alloc, point_lights_alloc, spot_lights_alloc})
            vmaFlushAllocation(graphics::internal::context.allocator,allocation,0,VK_WHOLE_SIZE);

	}

	void render(const graphics::internal::FrameData& fd) {
		auto& context = graphics::internal::context;

		vkResetCommandBuffer(fd.command_buffer, 0);
		VkCommandBufferBeginInfo begin_info{}; begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; vkBeginCommandBuffer(fd.command_buffer, &begin_info);

		VkRenderPassBeginInfo render_pass_info{}; render_pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO; render_pass_info.renderPass = context.render_pass; render_pass_info.framebuffer = fd.framebuffer; render_pass_info.renderArea.extent = context.swapchain_extent;
		VkClearValue clear_values[2]; clear_values[0].color = { {0.03f, 0.04f, 0.06f, 1.0f} }; clear_values[1].depthStencil = { 1.0f, 0 };
		render_pass_info.clearValueCount = 2; render_pass_info.pClearValues = clear_values;
		vkCmdBeginRenderPass(fd.command_buffer, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);

		VkViewport viewport{}; viewport.width = (float)context.swapchain_extent.width; viewport.height = (float)context.swapchain_extent.height; viewport.maxDepth = 1.0f;
		vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
		VkRect2D scissor{}; scissor.extent = context.swapchain_extent; vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

		vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

		VkBuffer v_bufs[] = { vertex_buffer }; VkDeviceSize offsets[] = { 0 };
		vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, v_bufs, offsets);
		vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);

		for (int i = 0; i < OBJECT_COUNT; ++i) {
			VkDescriptorSet sets[] = { scene_descriptor_set, model_descriptor_set[materialIndex[i]] };
            uint32_t offset=i*modelStride;
            Effect effect{effectTime,i==0 && animatedSampling};
            vkCmdPushConstants(fd.command_buffer,pipeline_layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(effect),&effect);
			vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 2, sets, 1, &offset);
			vkCmdDrawIndexed(fd.command_buffer, 24, 1, 0, 0, 0);
		}

		if (show_visualizers && visualizer_pipeline != VK_NULL_HANDLE) {
			struct VisPushConstants {
				glm::mat4 model;
				glm::vec4 color;
			} push_data;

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
                vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,visualizer_pipeline_layout,0,1,&scene_descriptor_set,0,nullptr);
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
					glm::vec3 dir = spot_lights[j].direction;
                    dir=glm::length(dir)>0.001f ? glm::normalize(dir) : glm::vec3(0,-1,0);

					glm::mat4 rot = glm::mat4(1.0f);
					float dot = glm::dot(default_dir, dir);
					if (dot < -0.9999f) rot=glm::rotate(rot,glm::radians(180.0f),glm::vec3(1,0,0));
                    else if (dot < 0.9999f) {
						float angle = acosf(glm::clamp(dot, -1.0f, 1.0f));
						glm::vec3 axis = glm::cross(default_dir, dir);
						if (glm::length(axis) > 0.0001f) {
							axis = glm::normalize(axis);
							rot = glm::rotate(glm::mat4(1.0f), angle, axis);
						}
					}

					float radialScale=4.0f*std::tan(glm::radians(spot_lights[j].outer_angle));
                    push_data.model = glm::translate(glm::mat4(1.0f), spot_lights[j].position) * rot * glm::scale(glm::mat4(1),glm::vec3(radialScale,radialScale,1));
					push_data.color = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
					vkCmdPushConstants(fd.command_buffer, visualizer_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(VisPushConstants), &push_data);

					vkCmdDraw(fd.command_buffer, line_vertex_count, 1, 0, 0);
				}
			}
		}

		vkCmdEndRenderPass(fd.command_buffer);
		vkEndCommandBuffer(fd.command_buffer);
	}
} // namespace application