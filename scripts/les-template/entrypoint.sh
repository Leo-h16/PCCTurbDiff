#!/bin/bash
# SPDX-FileCopyrightText: © 2024 Marten Lienen <m.lienen@tum.de> & Technical University of Munich
#
# SPDX-License-Identifier: MIT


# Entrypoint for the OpenFOAM docker container

# Set up OpenFOAM environment
source /opt/openfoam10/etc/bashrc

# Run the simulation
exec ./Allrun
