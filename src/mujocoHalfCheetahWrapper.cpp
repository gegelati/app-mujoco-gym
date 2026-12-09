#define _USE_MATH_DEFINES // To get M_PI
#include <math.h>

#include "mujocoHalfCheetahWrapper.h"




void MujocoHalfCheetahWrapper::reset(size_t seed, Learn::LearningMode mode, uint16_t iterationNumber, uint64_t generationNumber)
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

void MujocoHalfCheetahWrapper::doActions(std::vector<double> actionsID)
{
    this->registerStateAndAction(actionsID);

	auto x_pos_before = d_->qpos[0];
	do_simulation(actionsID, frame_skip_);
	auto x_pos_after = d_->qpos[0];
	auto x_vel = (x_pos_after - x_pos_before) / (m_->opt.timestep * frame_skip_);


	auto forward_reward = forward_reward_weight * x_vel;
	auto rewards = forward_reward;
	
	auto costs = control_cost(actionsID);

	auto reward = rewards - costs;

	this->computeState();

	// Incremente the reward.
	this->totalReward += reward;

	this->nbActionsExecuted++;
	
}

bool MujocoHalfCheetahWrapper::isCopyable() const
{
	return true;
}

Learn::LearningEnvironment* MujocoHalfCheetahWrapper::clone() const
{
	return new MujocoHalfCheetahWrapper(*this);
}

double MujocoHalfCheetahWrapper::getScore() const
{
	return totalReward;
}
double MujocoHalfCheetahWrapper::getUtility() const
{
	return totalReward;
}


bool MujocoHalfCheetahWrapper::isTerminal() const
{
	return false;
}

double MujocoHalfCheetahWrapper::control_cost(std::vector<double>& action) {
	double cost = 0;
	for (auto& a : action) cost += a * a;
	return control_cost_weight_ * cost;
}


void MujocoHalfCheetahWrapper::computeState(){
	int index = 0;
	int reduction = 0;
	int falseIndex = 0;
	bool classicMode = true;
	if(exclude_current_positions_from_observation_){
		reduction = 1;
	}
	for (int i = reduction; i < m_->nq; i++) 
	{
		if(classicMode || (index != 1 &&
		   index != 2 &&
		   index != 4 &&
		   index != 6)){
			currentState.setDataAt(typeid(double), falseIndex, d_->qpos[i]);
			
			falseIndex++;
		}
		index++;
	}
	for (int i = 0; i < m_->nv; i++) 
	{
		if(classicMode || (index != 9 &&
		   index != 12 &&
		   index != 15 &&
		   index != 16)){
			
			currentState.setDataAt(typeid(double), falseIndex, d_->qvel[i]);
			
			falseIndex++;
		}
		index++;
	}
}


void MujocoHalfCheetahWrapper::initialize_feet_info() {

	// Initialize values for feet contact
	feet_geom_ids_.clear();
	feet_geom_ids_.push_back(mj_name2id(m_, mjOBJ_GEOM, "ffoot"));
	feet_geom_ids_.push_back(mj_name2id(m_, mjOBJ_GEOM, "bfoot"));

	for (size_t j = 0; j < feet_geom_ids_.size(); ++j) {
		footGeomToIndex[feet_geom_ids_[j]] = j;
	}
}