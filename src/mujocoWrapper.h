#ifndef MUJOCO_WRAPPER_H
#define MUJOCO_WRAPPER_H

#include <gegelati.h>
#include <mujoco/mujoco.h>

/**
* \brief Base of the MuJoCo environments.
*
* The data source is the state, an array of stateSize doubles. An action is an
* array of nbActions doubles in [-1, 1].
*/
class MujocoWrapper : public Evaluation::ContinuousReinforcementEnvironment
{
protected:

	/// Randomness control
	RNG::RNG rng;

	/// Reward of the last action
	double lastReward = 0.0;

	/// Number of actions since the last reset
	uint64_t nbActionsExecuted = 0;

	uint64_t nbActions;
	uint64_t stateSize;

	/// Setter for the value at the given index of the state (the data source).
	void setStateAt(size_t index, double value);

	/// Get the action as a vector of doubles.
	std::vector<double> getActions(const Data::DataValue& action) const;

	/// Draw a value from the normal distribution N(0, 1) with rng (Box-Muller, the same values on every platform).
	double getNormal();

public:
	/// Maximum number of actions per episode (as gymnasium).
	static constexpr uint64_t MAX_STEPS = 1000;

	/**
	* \brief Default constructor.
	*
	* The state is set to 0.0 by default.
	*/
	MujocoWrapper(uint64_t nbActions, uint64_t stateSizes, uint64_t maxSteps = MAX_STEPS) :
		ContinuousReinforcementEnvironment(
			{ Dimensions::Requirement(Data::DataType::type<double>({ stateSizes })) }, nbActions, -1.0, 1.0, maxSteps),
		nbActions{nbActions}, stateSize{stateSizes}
	{
		this->dataSources.push_back(Data::DataValue::array1d(std::vector<double>(stateSizes, 0.0)));
	};

	/**
	* \brief Copy constructor for the MujocoWrapper.
	*
	* The data sources cannot be copied: the state is set to 0.0.
	*/
	MujocoWrapper(const MujocoWrapper& other) : MujocoWrapper(other.nbActions, other.stateSize, other.maxSteps) {}

	/// Inherited via ReinforcementEnvironment
	virtual void reset(size_t seed = 0) override;

	/// Inherited via ReinforcementEnvironment
	virtual double getLastReward() const override;

	/**
	* \brief Show the environment in a window, with GLFW (see MujocoRender).
	*
	* Each episode rendered is a replay of the window, shown while the
	* training goes on.
	*
	* \throw std::runtime_error if the application is built without render (MUJOCO_RENDER).
	*/
	virtual void render() override;

	// MuJoCo data structures
    mjModel* m_ = NULL;  // MuJoCo model
    mjData* d_ = NULL;   // MuJoCo data
    mjvCamera cam_;      // abstract camera
    mjvOption opt_;      // visualization options
    mjvScene scn_;       // abstract scene
    mjrContext con_;     // custom GPU context

    std::vector<double> init_qpos_;  // Initial positions
    std::vector<double> init_qvel_;  // Initial velocities

    std::string model_path_;  // Absolute path to model xml file
    int frame_skip_ = 5;  // Number of frames per simlation step
    int obs_size_;  // Number of variables in observation vector

    void initialize_simulation();

    void set_state(std::vector<double>& qpos, std::vector<double>& qvel);

    void do_simulation(std::vector<double>& ctrl, int n_frames);


	uint64_t getStateSize(){
		return stateSize;
	}

	std::string ExpandEnvVars(const std::string &str);

};

#endif // !MUJOCO_WRAPPER_H