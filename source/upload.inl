#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include <stdexcept>
namespace application {
using graphics::internal::context;
struct Texture {
  VkImage image{};
  VmaAllocation memory{};
  VkImageView view{};
};
static Texture textures[5];
static VkSampler sampler{};
static VkCommandPool uploadPool{};
static void checkUpload(VkResult result) {
  if (result != VK_SUCCESS)
    throw std::runtime_error("Vulkan upload failed");
}
template <class Record>
static void upload(const void *data, VkDeviceSize size, Record record) {
  VkBuffer stage{};
  VmaAllocation allocation{};
  VmaAllocationInfo mapped{};
  if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stage, allocation,
                    &mapped))
    throw std::runtime_error("Staging allocation failed");
  memcpy(mapped.pMappedData, data, size);
  checkUpload(vmaFlushAllocation(context.allocator, allocation, 0, size));
  VkCommandBufferAllocateInfo ai{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = uploadPool;
  ai.commandBufferCount = 1;
  VkCommandBuffer cmd{};
  checkUpload(vkAllocateCommandBuffers(context.device, &ai, &cmd));
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  checkUpload(vkBeginCommandBuffer(cmd, &begin));
  record(cmd, stage);
  checkUpload(vkEndCommandBuffer(cmd));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  checkUpload(
      vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE));
  checkUpload(vkQueueWaitIdle(context.graphics_queue));
  vkFreeCommandBuffers(context.device, uploadPool, 1, &cmd);
  vmaDestroyBuffer(context.allocator, stage, allocation);
}
template <class T>
static void uploadMesh(const std::vector<T> &data, VkBufferUsageFlags usage,
                       VkBuffer &buffer, VmaAllocation &alloc) {
  VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  info.size = data.size() * sizeof(T);
  info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo memory{};
  memory.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  checkUpload(vmaCreateBuffer(context.allocator, &info, &memory, &buffer,
                              &alloc, nullptr));
  upload(data.data(), info.size, [&](VkCommandBuffer cmd, VkBuffer stage) {
    VkBufferCopy copy{0, 0, info.size};
    vkCmdCopyBuffer(cmd, stage, buffer, 1, &copy);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 1, &barrier, 0,
                         nullptr, 0, nullptr);
  });
}
static void loadTexture(Texture &t, const char *path, VkFormat format) {
  int w, h, n;
  auto pixels = stbi_load(path, &w, &h, &n, 4);
  if (!pixels)
    throw std::runtime_error(path);
  VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  image.imageType = VK_IMAGE_TYPE_2D;
  image.format = format;
  image.extent = {uint32_t(w), uint32_t(h), 1};
  image.mipLevels = image.arrayLayers = 1;
  image.samples = VK_SAMPLE_COUNT_1_BIT;
  image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  VmaAllocationCreateInfo allocation{};
  allocation.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  checkUpload(vmaCreateImage(context.allocator, &image, &allocation, &t.image,
                             &t.memory, nullptr));
  VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  upload(pixels, VkDeviceSize(w) * h * 4,
         [&](VkCommandBuffer cmd, VkBuffer stage) {
           VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
           b.image = t.image;
           b.subresourceRange = range;
           b.srcQueueFamilyIndex = b.dstQueueFamilyIndex =
               VK_QUEUE_FAMILY_IGNORED;
           b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
           b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
           vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                                0, nullptr, 1, &b);
           VkBufferImageCopy copy{};
           copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
           copy.imageExtent = image.extent;
           vkCmdCopyBufferToImage(cmd, stage, t.image, b.newLayout, 1, &copy);
           b.oldLayout = b.newLayout;
           b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
           b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
           b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
           vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                                nullptr, 0, nullptr, 1, &b);
         });
  stbi_image_free(pixels);
  VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  view.image = t.image;
  view.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view.format = format;
  view.subresourceRange = range;
  checkUpload(vkCreateImageView(context.device, &view, nullptr, &t.view));
}
} // namespace application
