# MuJoCo environments, as the library app_mujoco_gym.
# Requires MuJoCo 3: run dl_mujoco.sh in mujoco-gym (it installs mujoco-gym/mujoco), or set MUJOCO_DIR to the folder
# of a MuJoCo release (on Windows, extract mujoco-X.Y.Z-windows-x86_64.zip of the releases).
set(MUJOCO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/mujoco" CACHE PATH "Folder of MuJoCo 3 (see dl_mujoco.sh).")

find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h HINTS ${MUJOCO_DIR}/include)
find_library(MUJOCO_LIBRARY NAMES mujoco HINTS ${MUJOCO_DIR}/lib)
if(NOT MUJOCO_INCLUDE_DIR OR NOT MUJOCO_LIBRARY)
    message(FATAL_ERROR "MuJoCo not found: run mujoco-gym/dl_mujoco.sh, or set MUJOCO_DIR, or set APP_MUJOCO_GYM to OFF.")
endif()
if(WIN32)
    # The executable needs mujoco.dll next to it.
    file(GLOB MUJOCO_DLL ${MUJOCO_DIR}/bin/*.dll)
    file(COPY ${MUJOCO_DLL} DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
endif()

file(GLOB MUJOCO_GYM_SOURCES src/*.cpp src/*.h)
add_library(app_mujoco_gym STATIC ${MUJOCO_GYM_SOURCES})
target_include_directories(app_mujoco_gym PUBLIC src ${MUJOCO_INCLUDE_DIR})
target_link_libraries(app_mujoco_gym PUBLIC GEGELATI::GEGELATI ${MUJOCO_LIBRARY})
# Folder of the models, e.g. MujocoAntWrapper(MUJOCO_MODELS_DIR "/ant.xml")
target_compile_definitions(app_mujoco_gym PUBLIC MUJOCO_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/mujoco_models")
