#include "Logger.h"

#include <spdlog/sinks/stdout_color_sinks.h>

void Logger::init() {
    auto consoleSink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    auto logger = std::make_shared<spdlog::logger>("Lucus", consoleSink);
    spdlog::set_default_logger(logger);
    spdlog::set_pattern("[%H:%M:%S.%e] [%s:%#] [%^%l%$] %v");
    spdlog::set_level(spdlog::level::trace);
}

std::shared_ptr<spdlog::logger> Logger::getLogger() {
    return spdlog::default_logger();
}
