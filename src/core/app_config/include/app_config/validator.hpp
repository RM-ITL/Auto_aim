#pragma once

#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "app_config/app_config.hpp"

namespace app_config
{

// 递归加载并深合并支持 `extends:` 分层继承的 YAML 文件（支持单路径字符串或路径列表，
// 相对路径相对当前文件所在目录解析；允许合法菱形继承，对循环继承与缺失父文件抛 std::runtime_error）。
YAML::Node load_merged_yaml(const std::string & yaml_path);

// 静态白名单检查合并后的配置树，返回全部未知键路径（如 "Planner.air_drag"），供调用方打印 WARN 而不中断启动。
std::vector<std::string> collect_unknown_keys(const YAML::Node & root);

std::vector<std::string> validate_collect_errors(const AppConfig & cfg, const YAML::Node & root);
void validate(const AppConfig & cfg, const YAML::Node & root);

}  // namespace app_config
