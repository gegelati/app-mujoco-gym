#define _USE_MATH_DEFINES // To get M_PI
#include <math.h>

#include "mujocoAntWrapper.h"




void MujocoAntWrapper::reset(size_t seed, Learn::LearningMode mode, uint16_t iterationNumber, uint64_t generationNumber)
{
	MujocoWrapper::reset(seed, mode, iterationNumber, generationNumber);


	std::vector<double> qpos(m_->nq);
	for (size_t i = 0; i < qpos.size(); i++) {
		qpos[i] = init_qpos_[i] + this->rng.getDouble(-reset_noise_scale_, reset_noise_scale_);
	}
	std::vector<double> qvel(m_->nv);
	for (size_t i = 0; i < qvel.size(); i++) {
		qvel[i] = init_qvel_[i] + this->rng.getDouble(0.0, reset_noise_scale_);
	}
	mj_resetData(m_, d_);
	set_state(qpos, qvel);
	this->computeState();

}

void MujocoAntWrapper::doActions(std::vector<double> actionsID)
{
    this->registerStateAndAction(actionsID);
	auto x_pos_before = d_->qpos[0];

	do_simulation(actionsID, frame_skip_);
	auto x_pos_after = d_->qpos[0];
	auto x_vel = (x_pos_after - x_pos_before) / (m_->opt.timestep * frame_skip_);
	auto forward_reward = x_vel * forward_reward_weight;
	auto rewards = forward_reward;
	
	auto ctrl_cost = control_cost(actionsID);
	auto costs = ctrl_cost;
	auto reward = rewards - costs;

	this->computeState();

	double healthyReward = healthy_reward();

	// Incremente the reward.
	this->totalReward += reward + int(use_healthy_reward) * healthyReward;
	this->totalUtility += reward + healthyReward;

	this->nbActionsExecuted++;

}

bool MujocoAntWrapper::isCopyable() const
{
	return true;
}

Learn::LearningEnvironment* MujocoAntWrapper::clone() const
{
	return new MujocoAntWrapper(*this);
}

double MujocoAntWrapper::getScore() const
{
	return totalReward;
}
double MujocoAntWrapper::getUtility() const
{
	return totalUtility;
}

bool MujocoAntWrapper::isUsingUtility() const
{
	return !use_healthy_reward;
}

bool MujocoAntWrapper::isTerminal() const
{
	return (terminate_when_unhealthy_ && !is_healthy());
}

double MujocoAntWrapper::healthy_reward() {
	return static_cast<double>(is_healthy()) * healthy_reward_;
}

double MujocoAntWrapper::control_cost(std::vector<double>& action) {
	double cost = 0;
	for (auto& a : action) cost += a * a;
	return control_cost_weight_ * cost;
}


bool MujocoAntWrapper::is_healthy() const{
	for (int i = 0; i < m_->nq; i++)
		if (!std::isfinite(d_->qpos[i])) return false;
	for (int i = 0; i < m_->nv; i++)
		if (!std::isfinite(d_->qvel[i])) return false;
	return (d_->qpos[2] >= healthy_z_range_[0] &&
			d_->qpos[2] <= healthy_z_range_[1]);
}


void MujocoAntWrapper::computeState(){
	int index = 0;
	int reduction = 0;
	int falseIndex = 0;
	bool classicMode = true;
	if(exclude_current_positions_from_observation_){
		reduction = 2;
	}
	for (int i = reduction; i < m_->nq; i++) 
	{
		if(classicMode || (index != 2 &&
		   index != 3 &&
		   index != 8)){
			currentState.setDataAt(typeid(double), falseIndex, d_->qpos[i]);
			falseIndex++;
		}
		index++;
	}
	for (int i = 0; i < m_->nv; i++) 
	{
		if(classicMode || (index != 13 &&
		   !(index > 15 &&
		   index < 21) && 
		   index != 22 && 
		   index != 24 && 
		   index != 25)){
			currentState.setDataAt(typeid(double), falseIndex, d_->qvel[i]);
			falseIndex++;
		}
		index++;
	}
}

void MujocoAntWrapper::initialize_feet_info() {

	// Initialize values for feet contact
	feet_geom_ids_.clear();
	feet_geom_ids_.push_back(mj_name2id(m_, mjOBJ_GEOM, "left_ankle_geom"));
	feet_geom_ids_.push_back(mj_name2id(m_, mjOBJ_GEOM, "right_ankle_geom"));
	feet_geom_ids_.push_back(mj_name2id(m_, mjOBJ_GEOM, "third_ankle_geom"));
	feet_geom_ids_.push_back(mj_name2id(m_, mjOBJ_GEOM, "fourth_ankle_geom"));

	for (size_t j = 0; j < feet_geom_ids_.size(); ++j) {
		footGeomToIndex[feet_geom_ids_[j]] = j;
	}
}