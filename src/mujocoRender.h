#ifndef MUJOCO_RENDER_H
#define MUJOCO_RENDER_H

#include <cstdint>
#include <string>
#include <vector>

/**
 * Namespace for rendering the MuJoCo environments with GLFW.
 *
 * The frames are shown in their own thread, so the replays are shown while
 * the training goes on, as for the pendulum and the Atari games.
 */
namespace MujocoRender {
	/// Maximum number of frames of a replay, the next ones are dropped (the MAX_STEPS of the environments).
	constexpr size_t MAX_FRAMES = 1000;

	/**
	 * \brief Add a frame to the replay shown by the display.
	 *
	 * The first frame starts the display in its own thread (see
	 * controllerLoop). A frame 0 starts a new replay, which replaces the
	 * previous one. When the program ends, it waits for the window to be
	 * closed.
	 *
	 * \param[in] frame number of the frame in its replay.
	 * \param[in] modelPath path of the XML model, loaded again by the display, read with the frame 0.
	 * \param[in] qpos positions of the joints (qpos of mjData).
	 * \param[in] frameDuration duration of a frame in seconds (timestep times frame skip), read with the frame 0.
	 */
	void addFrame(uint64_t frame, const std::string &modelPath, std::vector<double> qpos, double frameDuration);

	/**
	 * \brief Choose the camera of the display.
	 *
	 * The default camera is the camera "track" of the model, if it has one.
	 * The free camera follows the torso, and it can be moved with the mouse:
	 * left button to rotate, right button to move, middle button or scroll
	 * to zoom, with shift for the horizontal moves.
	 *
	 * \param[in] enable whether the free camera is used.
	 */
	void setFreeCamera(bool enable);

	/**
	 * \brief Controller loop for the display of replays.
	 *
	 * Shows the frames added by addFrame, at the speed of the simulation. It
	 * is launched in its own thread by addFrame.
	 *
	 * Keys: 't' deactivates and reactivates the new replays, 'c' switches
	 * between the camera "track" and the free camera, 'q' (or closing the
	 * window) closes the display.
	 */
	void controllerLoop();
}

#endif // MUJOCO_RENDER_H
