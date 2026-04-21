# Autonomous Robotic Arm Maze Navigator (CRS93/CRS97)

## Overview
[cite_start]This project implements an autonomous control program for industrial robotic manipulators (CRS93 and CRS97). The primary objective is to visually locate a physical maze within the robot's workspace and guide a hoop attached to the end-effector through the maze trajectory without touching the wireframe. 

[cite_start]Developed as a semester project for the Robotics course at the Czech Technical University in Prague (CTU).

## Key Technologies & Mathematical Concepts
* [cite_start]**Computer Vision (OpenCV):** Detection and localization of the maze using ArUco markers.
* [cite_start]**Coordinate Transformation:** Utilizing a $3\times3$ Homography matrix to accurately map 2D image coordinates (pixels) to the 3D physical workspace coordinates of the robot's base.
* [cite_start]**Kinematics:** Processing the end-effector pose ($T_{tool}$) through an Inverse Kinematics (IK) solver to compute joint coordinates ($q_1 \dots q_6$). The algorithm optimizes for minimal configuration changes between steps to ensure smooth arm movement. Forward Kinematics (FK) is used for joint limit validation.
* [cite_start]**Trajectory Generation:** Creating dense paths by applying linear interpolation between structural maze waypoints.

## System Pipeline
1. [cite_start]**Vision:** A static camera captures the scene. OpenCV detects the ArUco markers placed on the maze platform.
2. [cite_start]**Localization:** The center and orientation of the maze are computed based on the markers. A Homography transformation converts these localized coordinates into the global frame of the robot.
3. [cite_start]**Path Planning:** Pre-defined local maze waypoints are transformed into global coordinates using rotation and translation matrices. The path is then densified via interpolation.
4. [cite_start]**Execution:** The IK solver calculates reachable joint configurations for each point, applying a fixed downward tool orientation to safely traverse the structure.

## Limitations & Future Work
* [cite_start]The system successfully and reliably navigates planar mazes (Types A, B, C). 
* [cite_start]Currently, the algorithm utilizes a fixed end-effector orientation (facing downwards), which limits the ability to solve highly complex, 3D-angled mazes (Type D) due to singularity constraints.
* [cite_start]**Future improvements** include implementing dynamic tool orientation to avoid singularities and introducing search algorithms (e.g., BFS) to find the most "cost-effective" path that minimizes the total sum of joint rotations.