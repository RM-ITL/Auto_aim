#include "logger.hpp"

#include <fmt/chrono.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace utils
{
namespace
{
std::shared_ptr<spdlog::logger> logger_ = nullptr;
std::once_flag logger_once_flag;

void init_logger()
{
  std::vector<spdlog::sink_ptr> sinks;
  auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
  console_sink->set_level(spdlog::level::debug);
  sinks.push_back(console_sink);

  std::error_code ec;
  std::filesystem::create_directories("logs", ec);
  if (!ec) {
    try {
      auto file_name = fmt::format("logs/{:%Y-%m-%d_%H-%M-%S}.log", std::chrono::system_clock::now());
      auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(file_name, true);
      file_sink->set_level(spdlog::level::debug);
      sinks.push_back(file_sink);
    } catch (const spdlog::spdlog_ex &) {
      // 文件 sink 不可用时优雅降级仅保留控制台日志，不抛异常中止节点
    }
  }

  logger_ = std::make_shared<spdlog::logger>("", sinks.begin(), sinks.end());
  logger_->set_level(spdlog::level::debug);
  logger_->flush_on(spdlog::level::info);
}
}  // namespace

void set_logger()
{
  std::call_once(logger_once_flag, init_logger);
}

std::shared_ptr<spdlog::logger> logger()
{
  std::call_once(logger_once_flag, init_logger);
  return logger_;
}

}  // namespace utils
