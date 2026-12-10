#include <atomic>
#include <chrono>
#include <deque>
#include <iostream>
#include <mutex>
#include <thread>

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include "mujocoRender.h"

// Size of the window.
constexpr int WINDOW_WIDTH = 1200;
constexpr int WINDOW_HEIGHT = 900;

// Duration of a loop of the display without frame (60 per second), to keep the free camera moving.
constexpr double IDLE_DURATION = 1.0 / 60.0;

/// A frame of a replay.
struct Frame {
	uint64_t number;
	std::vector<double> qpos;
};

// Replay filled by addFrame and shown by the display thread, with its model and the duration of its frames.
static std::mutex replayMutex;
static std::deque<Frame> replay;
static std::string replayModelPath;
static double replayFrameDuration = IDLE_DURATION;

// Number of replays started, shown by the display.
static uint64_t nbReplays = 0;

// Boolean value for closing the display.
static std::atomic<bool> exitDisplay{false};

// Boolean value for activating and disabling the new replays.
static std::atomic<bool> toggleDisplay{true};

// Boolean value for using the free camera instead of the camera "track".
static std::atomic<bool> freeCamera{false};

// MuJoCo data structures of the display, used only by its thread (and the GLFW callbacks, called by glfwPollEvents).
static mjModel *m = nullptr;  // MuJoCo model
static mjData *d = nullptr;   // MuJoCo data
static mjvCamera cam;         // abstract camera
static mjvOption opt;         // visualization options
static mjvScene scn;          // abstract scene
static mjrContext con;        // custom GPU context

// mouse interaction
static bool button_left = false;
static bool button_middle = false;
static bool button_right = false;
static double lastx = 0;
static double lasty = 0;

/**
 * \brief Thread of the display, which the end of the program waits for.
 */
static struct DisplayThread {
	std::thread thread;

	~DisplayThread() {
		if (thread.joinable()) {
			std::cout << std::endl << "Close the MuJoCo window to exit." << std::endl;
			thread.join();
		}
	}
} displayThread;

void MujocoRender::addFrame(uint64_t frame, const std::string &modelPath, std::vector<double> qpos, double frameDuration) {
	// The display is closed, or the new replays are deactivated.
	if (exitDisplay || !toggleDisplay) {
		return;
	}

	std::lock_guard<std::mutex> lock(replayMutex);

	// The first frame starts the display.
	if (!displayThread.thread.joinable()) {
		displayThread.thread = std::thread(MujocoRender::controllerLoop);
	}

	// A frame 0 starts a new replay.
	if (frame == 0) {
		replay.clear();
		nbReplays++;
		replayModelPath = modelPath;
		replayFrameDuration = frameDuration;
	}
	if (replay.size() < MAX_FRAMES) {
		replay.push_back({frame, std::move(qpos)});
	}
}

void MujocoRender::setFreeCamera(bool enable) {
	freeCamera = enable;
}

// keyboard callback
static void keyboard(GLFWwindow *window, int key, int scancode, int act, int mods) {
	if (act != GLFW_PRESS) {
		return;
	}
	if (key == GLFW_KEY_Q) {
		exitDisplay = true;
	} else if (key == GLFW_KEY_T) {
		std::cout << std::endl << "Display " << ((toggleDisplay) ? "de" : "re") << "activated." << std::endl;
		toggleDisplay = !toggleDisplay;
	} else if (key == GLFW_KEY_C) {
		freeCamera = !freeCamera;
	}
}

// mouse button callback
static void mouse_button(GLFWwindow *window, int button, int act, int mods) {
	// update button state
	button_left = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
	button_middle = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);
	button_right = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);

	// update mouse position
	glfwGetCursorPos(window, &lastx, &lasty);
}

// mouse move callback
static void mouse_move(GLFWwindow *window, double xpos, double ypos) {
	// no buttons down, or fixed camera: nothing to do
	if ((!button_left && !button_middle && !button_right) || cam.type != mjCAMERA_FREE) {
		return;
	}

	// compute mouse displacement, save
	double dx = xpos - lastx;
	double dy = ypos - lasty;
	lastx = xpos;
	lasty = ypos;

	// get current window size
	int width, height;
	glfwGetWindowSize(window, &width, &height);

	// get shift key state
	bool mod_shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
					  glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);

	// determine action based on mouse button
	mjtMouse action;
	if (button_right) {
		action = mod_shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
	} else if (button_left) {
		action = mod_shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
	} else {
		action = mjMOUSE_ZOOM;
	}

	// move camera
	mjv_moveCamera(m, action, dx / height, dy / height, &scn, &cam);
}

// scroll callback
static void scroll(GLFWwindow *window, double xoffset, double yoffset) {
	if (cam.type != mjCAMERA_FREE) {
		return;
	}
	// emulate vertical mouse motion = 5% of window height
	mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -0.05 * yoffset, &scn, &cam);
}

/**
 * \brief Set the camera: the camera "track" of the model, or the free camera.
 *
 * \param[in] free whether the free camera is used (always, if the model has no camera "track").
 */
static void setCamera(bool free) {
	mjv_defaultCamera(&cam);

	// Select the camera defined in the XML model, e.g., "track"
	int cam_id = mj_name2id(m, mjOBJ_CAMERA, "track");
	if (cam_id >= 0 && !free) {
		cam.type = mjCAMERA_FIXED;
		cam.fixedcamid = cam_id;
	} else if (cam_id >= 0) {
		cam.lookat[0] = 0;
		cam.lookat[1] = 1;
		cam.lookat[2] = 0.5;

		cam.distance = 4.123;   // sqrt(0^2 + (-4)^2 + 1^2)
		cam.azimuth = 90.0;     // matches "side view" orientation
		cam.elevation = -14.0;  // gives the downward tilt similar to (0 -4 1)
	} else {
		mjv_defaultFreeCamera(m, &cam);
	}
}

/**
 * \brief Free the model of the display and its visualization structures.
 */
static void freeModel() {
	if (m != nullptr) {
		mjv_freeScene(&scn);
		mjr_freeContext(&con);
		mj_deleteData(d);
		mj_deleteModel(m);
		m = nullptr;
		d = nullptr;
	}
}

/**
 * \brief Load the model of the display and make its visualization structures.
 *
 * \param[in] path path of the XML model.
 * \param[in] free whether the free camera is used.
 * \return false if the model could not be loaded.
 */
static bool loadModel(const std::string &path, bool free) {
	freeModel();

	char error[1000] = "Could not load binary model";
	m = mj_loadXML(path.c_str(), 0, error, 1000);
	if (m == nullptr) {
		std::cerr << "MuJoCo: could not load the model " << path << " - " << error << std::endl;
		return false;
	}
	d = mj_makeData(m);

	mjv_defaultOption(&opt);
	mjv_defaultScene(&scn);
	mjr_defaultContext(&con);

	// create scene and context
	mjv_makeScene(m, &scn, 2000);
	mjr_makeContext(m, &con, mjFONTSCALE_150);

	setCamera(free);
	return true;
}

void MujocoRender::controllerLoop() {
	// init GLFW
	if (!glfwInit()) {
		std::cerr << "Could not initialize GLFW" << std::endl;
		exitDisplay = true;
		return;
	}

	GLFWwindow *window = nullptr;
	std::string shownModelPath;
	uint64_t shownReplay = 0;
	bool shownFreeCamera = freeCamera;

	while (!exitDisplay) {
		const auto start = std::chrono::steady_clock::now();

		// Take the next frame of the replay, if any.
		Frame frame;
		bool hasFrame = false;
		std::string modelPath;
		double frameDuration = IDLE_DURATION;
		uint64_t replayNumber = 0;
		{
			std::lock_guard<std::mutex> lock(replayMutex);
			if (!replay.empty()) {
				frame = std::move(replay.front());
				replay.pop_front();
				hasFrame = true;
				modelPath = replayModelPath;
				frameDuration = replayFrameDuration;
			}
			replayNumber = nbReplays;
		}

		if (hasFrame) {
			// create window, make OpenGL context current
			if (window == nullptr) {
				window = glfwCreateWindow(WINDOW_WIDTH, WINDOW_HEIGHT, "MuJoCo", nullptr, nullptr);
				if (window == nullptr) {
					std::cerr << "GLFW: could not open the window." << std::endl;
					break;
				}
				glfwMakeContextCurrent(window);
				glfwSwapInterval(0);

				// install GLFW mouse and keyboard callbacks
				glfwSetKeyCallback(window, keyboard);
				glfwSetCursorPosCallback(window, mouse_move);
				glfwSetMouseButtonCallback(window, mouse_button);
				glfwSetScrollCallback(window, scroll);
			}

			// Load the model of the replay, if it changed.
			if (modelPath != shownModelPath) {
				shownFreeCamera = freeCamera;
				if (!loadModel(modelPath, shownFreeCamera)) {
					break;
				}
				shownModelPath = modelPath;
			}
			if (replayNumber != shownReplay) {
				shownReplay = replayNumber;
				glfwSetWindowTitle(window, ("MuJoCo - replay " + std::to_string(shownReplay)).c_str());
			}

			// State of the frame.
			for (int i = 0; i < m->nq && i < (int) frame.qpos.size(); i++) {
				d->qpos[i] = frame.qpos[i];
			}
			mj_forward(m, d);
		}

		if (m != nullptr) {
			// Camera switched with the key 'c'.
			if (freeCamera != shownFreeCamera) {
				shownFreeCamera = freeCamera;
				setCamera(shownFreeCamera);
			}

			// The free camera follows the torso.
			int torso_id = mj_name2id(m, mjOBJ_BODY, "torso");
			if (cam.type == mjCAMERA_FREE && torso_id >= 0) {
				cam.lookat[0] = d->xpos[3 * torso_id];
			}

			// Get framebuffer viewport
			mjrRect viewport = {0, 0, 0, 0};
			glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

			// Update scene and render
			mjv_updateScene(m, d, &opt, nullptr, &cam, mjCAT_ALL, &scn);
			mjr_render(viewport, &scn, &con);
			glfwSwapBuffers(window);
		}

		// Process pending GUI events, call GLFW callbacks
		glfwPollEvents();
		if (window != nullptr && glfwWindowShouldClose(window)) {
			exitDisplay = true;
		}

		// Wait for the end of the frame.
		const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
		if (elapsed.count() < frameDuration) {
			std::this_thread::sleep_for(std::chrono::duration<double>(frameDuration - elapsed.count()));
		}
	}
	exitDisplay = true;
	freeModel();
	if (window != nullptr) {
		glfwDestroyWindow(window);
	}
	glfwTerminate();
	std::cout << std::endl << "Display closed, the training goes on." << std::endl;
}
