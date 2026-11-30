"""Every agent the harness can run, by name."""

from noma.agents.believers import AllReadingsFree, InformationGain, InformationGainPerCost, ProbabilityOverCost
from noma.agents.random_agent import RandomAgent
from noma.agents.scripted import ScriptedAgent

AGENTS = {
    a.name: a
    for a in (AllReadingsFree, InformationGainPerCost, InformationGain, ProbabilityOverCost, ScriptedAgent, RandomAgent)
}
