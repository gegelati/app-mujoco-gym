# MuJoCo environments, as the library app_mujoco_gym.
# Requires MuJoCo 3: run dl_mujoco.sh (it installs mujoco-gym/lib_mujoco, on Linux, macOS and Windows with Git Bash),
# or set MUJOCO_DIR to the folder of a MuJoCo release.
set(MUJOCO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/lib_mujoco" CACHE PATH "Folder of MuJoCo 3 (see dl_mujoco.sh).")

# ${MUJOCO_DIR} itself holds mujoco.framework on macOS.
find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h HINTS ${MUJOCO_DIR}/include ${MUJOCO_DIR})
find_library(MUJOCO_LIBRARY NAMES mujoco HINTS ${MUJOCO_DIR}/lib ${MUJOCO_DIR})
if(NOT MUJOCO_INCLUDE_DIR OR NOT MUJOCO_LIBRARY)
    message(FATAL_ERROR "MuJoCo not found: run mujoco-gym/dl_mujoco.sh, or set MUJOCO_DIR, or set APP_MUJOCO_GYM to OFF.")
endif()
if(WIN32)
    # The executable needs mujoco.dll next to it.
    file(GLOB MUJOCO_DLL ${MUJOCO_DIR}/bin/*.dll)
    file(COPY ${MUJOCO_DLL} DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
endif()

file(GLOB MUJOCO_GYM_SOURCES src/*.cpp src/*.h)
# The render is added below if MUJOCO_RENDER is ON.
list(FILTER MUJOCO_GYM_SOURCES EXCLUDE REGEX "/mujocoRender\\.(cpp|h)$")
add_library(app_mujoco_gym STATIC ${MUJOCO_GYM_SOURCES})
target_include_directories(app_mujoco_gym PUBLIC src ${MUJOCO_INCLUDE_DIR})
target_link_libraries(app_mujoco_gym PUBLIC GEGELATI::GEGELATI ${MUJOCO_LIBRARY})

# *******************************************
# **************** RENDER *******************
# *******************************************
# MujocoWrapper::render shows the environment in a window, with GLFW (see src/mujocoRender.h), e.g. libglfw3-dev on
# Ubuntu. OFF by default: GLFW needs a display and OpenGL, which machines such as clusters may not have.
option(MUJOCO_RENDER "Render the MuJoCo environments with GLFW (see MujocoWrapper::render)." OFF)

if(MUJOCO_RENDER)
    find_package(glfw3 QUIET)
    if(NOT TARGET glfw)
        message(FATAL_ERROR "GLFW not found ! (install it, e.g. libglfw3-dev on Ubuntu, or set MUJOCO_RENDER to OFF)")
    endif()
    target_sources(app_mujoco_gym PRIVATE src/mujocoRender.cpp src/mujocoRender.h)
    target_compile_definitions(app_mujoco_gym PRIVATE MUJOCO_RENDER)
    target_link_libraries(app_mujoco_gym PUBLIC glfw)
endif()

# Folder of the models, e.g. MujocoAntWrapper(MUJOCO_MODELS_DIR "/ant.xml")
target_compile_definitions(app_mujoco_gym PUBLIC MUJOCO_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/mujoco_models")
