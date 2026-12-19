"""The four controller families. ``plant`` holds the linear plants and the simulators of
cruise control and cart-pole, ``llm_agents`` the model roles of cruise control and
``vector_agents`` those of cart-pole, and ``ship`` and ``twomass`` the plant and the roles
of ship heading and of the two-mass spring drive. The true quality of a controller is
computed by simulating its plant, which no role sees."""
