#ifndef LUCUS_LOGGER_H
#define LUCUS_LOGGER_H

#ifndef NDEBUG
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_DEBUG
#else
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_INFO
#endif
#include <spdlog/spdlog.h>

#define LUCUS_TRACE(...)    SPDLOG_LOGGER_TRACE(Logger::getLogger(), __VA_ARGS__)
#define LUCUS_DEBUG(...)    SPDLOG_LOGGER_DEBUG(Logger::getLogger(), __VA_ARGS__)
#define LUCUS_INFO(...)     SPDLOG_LOGGER_INFO(Logger::getLogger(), __VA_ARGS__)
#define LUCUS_WARN(...)     SPDLOG_LOGGER_WARN(Logger::getLogger(), __VA_ARGS__)
#define LUCUS_ERROR(...)    SPDLOG_LOGGER_ERROR(Logger::getLogger(), __VA_ARGS__)
#define LUCUS_FATAL(...)    SPDLOG_LOGGER_CRITICAL(Logger::getLogger(), __VA_ARGS__)
#define LUCUS_LOGGER_INIT   Logger::init();

namespace Logger {
    void init();

    std::shared_ptr<spdlog::logger> getLogger();
};

#endif //LUCUS_LOGGER_H
