#define _USE_MATH_DEFINES // To get M_PI
#include <math.h>
#include <limits>

#include "mujocoWrapper.h"
#ifdef MUJOCO_RENDER
#include "mujocoRender.h"
#endif


void MujocoWrapper::setStateAt(size_t index, double value)
{
	this->dataSources.at(0).setScalarAt<double>(value, index);
}

std::vector<double> MujocoWrapper::getActions(const Data::DataValue& action) const
{
	std::vector<double> actions(this->nbActions);
	for (size_t i = 0; i < this->nbActions; i++) {
		actions[i] = action.view().getScalarAt<double>(i);
	}
	return actions;
}

double MujocoWrapper::getNormal()
{
	const double u1 = this->rng.getDouble(std::numeric_limits<double>::min(), 1.0);
	const double u2 = this->rng.getDouble(0.0, 1.0);
	return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}

void MujocoWrapper::reset(size_t seed)
{
	// Reset the RNG
	this->rng.setSeed(seed);
	this->nbActionsExecuted = 0;
	this->lastReward = 0.0;
}

double MujocoWrapper::getLastReward() const
{
	return this->lastReward;
}

void MujocoWrapper::render()
{
#ifdef MUJOCO_RENDER
	MujocoRender::addFrame(this->nbActionsExecuted, this->model_path_, std::vector<double>(d_->qpos, d_->qpos + m_->nq),
						   m_->opt.timestep * frame_skip_);
#else
	throw std::runtime_error("MujocoWrapper::render: the application is built without render, set MUJOCO_RENDER to ON");
#endif
}





void MujocoWrapper::initialize_simulation() {

	// Load and compile model
	char error[1000] = "Could not load binary model";
	m_ = mj_loadXML(model_path_.c_str(), 0, error, 1000);
	if (!m_) {
		char formattedError[256];
		sprintf(formattedError, "Load model error: %s", error);
		mju_error("%s", formattedError);
	}
	// Make data
	d_ = mj_makeData(m_);

	std::copy_n(d_->qpos, m_->nq, back_inserter(init_qpos_));
	std::copy_n(d_->qvel, m_->nv, back_inserter(init_qvel_));
}

void MujocoWrapper::set_state(std::vector<double>& qpos, std::vector<double>& qvel) {
	// Set the joints position qpos and velocity qvel of the model.
	// Note: `qpos` and `qvel` is not the full physics state for all mujoco
	// models/environments
	// https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjtstate

	for (int i = 0; i < m_->nq; i++) d_->qpos[i] = qpos[i];
	for (int i = 0; i < m_->nv; i++) d_->qvel[i] = qvel[i];
	mj_forward(m_, d_);
}


void MujocoWrapper::do_simulation(std::vector<double>& ctrl, int n_frames) {
	for (int i = 0; i < m_->nu && i < static_cast<int>(ctrl.size()); i++) {
		d_->ctrl[i] = ctrl[i];
	}
	for (int i = 0; i < n_frames; i++) {
		mj_step(m_, d_);
	}
	// As of MuJoCo 2.0, force - related quantities like cacc are not
	// computed unless there's a force sensor in the model. See https:
	// // github.com/openai/gym/issues/1541
	mj_rnePostConstraint(m_, d_);
}


std::string MujocoWrapper::ExpandEnvVars(const std::string &str) {
	std::string result;
	size_t pos = 0;

	while (pos < str.length()) {
		if (str[pos] == '$') {
			size_t start = pos + 1;
			size_t end = start;

			// Handle ${VAR} format
			if (start < str.length() && str[start] == '{') {
				end = str.find('}', start);
				if (end != std::string::npos) {
					std::string varName =
						str.substr(start + 1, end - start - 1);
					const char *varValue = getenv(varName.c_str());
					if (varValue) {
						result += varValue;
					}
					pos = end + 1;
					continue;
				}
			}

			// Handle $VAR format
			while (end < str.length() &&
				(isalnum(str[end]) || str[end] == '_')) {
				++end;
			}
			std::string varName = str.substr(start, end - start);
			const char *varValue = getenv(varName.c_str());
			if (varValue) {
				result += varValue;
			}
			pos = end;
		} else {
			result += str[pos];
			++pos;
		}
	}
	return result;
}


