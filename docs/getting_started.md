# Getting started
Mesa is a modular framework for building, analyzing and visualizing agent-based models.

**Agent-based models** are computer simulations involving multiple entities (the agents) acting and interacting with one another based on their programmed behavior. Agents can be used to represent living cells, animals, individual humans, even entire organizations or abstract entities. Sometimes, we may have an understanding of how the individual components of a system behave, and want to see what system-level behaviors and effects emerge from their interaction. Other times, we may have a good idea of how the system overall behaves, and want to figure out what individual behaviors explain it. Or we may want to see how to get agents to cooperate or compete most effectively. Or we may just want to build a cool toy with colorful little dots moving around.

## Overview
If you want to get a general idea of Mesa’s features and structure, start here:

- [Overview of the MESA library](overview): Learn about the core concepts and components of Mesa.

## Tutorials
If you want to learn how to build agent-based models step by step using Mesa, follow these tutorials:

- [Creating Your First Model](tutorials/0_first_model): Learn how to create your first Mesa model.
- [AgentSet](tutorials/1_agentset): Learn how to more effectively manage agents with Mesa's AgentSet.
- [Agent Activation](tutorials/2_agent_activation): Learn different ways to activate agents using `do`, `shuffle_do`, and `map` — covering random, sequential, simultaneous, staged, type-based, and conditional activation patterns.
- [Event Scheduling](tutorials/3_event_scheduling): Learn how to schedule events and manage time in your Mesa model.
- [Choosing a time step and an update order](time_and_order): Learn how to choose them, and how to test whether they change your results.
- [Copying a running model](copying_models): Try a policy halfway through a run, or see what can still happen.
- [Adding Space](tutorials/4_adding_space): Learn how to add space to your Mesa model and understand Mesa's space architecture.
- [Collecting Data](tutorials/5_collecting_data): Learn how to collect model level and agent level data with Mesa's DataCollector.
- [Basic Visualization](tutorials/6_visualization_basic): Learn how to build an interactive dashboard with Mesa's visualization module.
- [Dynamic Agent Visualization](tutorials/7_visualization_dynamic_agents): Learn how to dynamically represent your agents in your interactive dashboard.
- [Visualization using SpaceRenderer](tutorials/8_visualization_rendering_with_space_renderer): Learn how to use SpaceRenderer to its full extent to enhance your visualizations.
- [Property Layer Visualization](tutorials/9_visualization_property_layer_visualization): Learn how to visualize property layers in Mesa.
- [Custom Visualization Components](tutorials/10_visualization_custom): Learn how to add custom visual components to your interactive dashboard.
- [Discrete Event Simulation](tutorials/11_discrete_event_simulation): Learn how to build a pure event-driven model with `schedule_event` and validate it against queuing theory.
- [Hybrid ABM-DEVS Models](tutorials/12_hybrid_abm_devs): Learn how to combine `step()`-based agent activation with scheduled events in a spatial epidemic model.
- [Agent Actions](tutorials/13_agent_actions): Learn how to give agents timed, interruptible actions with the experimental actions API, and how an agent decides what to do next.

## Examples
Mesa ships with a collection of example models. These are classic ABMs, so if you are familiar with ABMs and want to get a quick sense of how MESA works, these examples are great place to start. You can find them [here](examples), or try five of them in the [online demo](https://mesa.readthedocs.io/latest/demo/).

## Further resources
To further explore Mesa and its features, we have the following resources available:

### Best practices
- [Mesa best practices](best-practices): an overview of tips and guidelines for using MESA.

### API documentation
- [Mesa API reference](apis/api_main.md): Detailed documentation of Mesa's classes and functions.

### Repository of models built using MESA
- [Mesa Examples repository](https://github.com/mesa/mesa-examples): A collection of example models demonstrating various Mesa features and modeling techniques.

### Migration guide
- [Migration guide](migration_guide): If you're upgrading from an earlier version of Mesa, this guide will help you navigate the changes in each major version.

### Source Code and development
- [Mesa GitHub repository](https://github.com/mesa/mesa): Access the full source code of Mesa, contribute to its development, or report issues.
- [Mesa release notes](https://github.com/mesa/mesa/releases): View the detailed changelog of Mesa, including all past releases and their features.

### Community and support
- [Mesa GitHub Discussions](https://github.com/mesa/mesa/discussions): Join discussions, ask questions, and connect with other Mesa users.
- [Discord](https://discord.gg/UUGJvdtEJu): Real-time chat for quick questions and community interaction.

Enjoy modelling with Mesa, and feel free to reach out!






