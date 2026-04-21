import numpy as np
import cv2
import utils
from pathlib import Path
import os
from mazes import MAZE_LIB
import time


# <><><><>  CONFIG  <><><><><>
LOOP_LENGTH = 0.135

MAZE_APPROACH_HEIGHT = 0.30

# aruco IDs, ordered top left, then bottom right
ARUCO_IDS = ['1', '2']


# where is the loop pointing with no wrist rotation
LOOP_VECTOR = np.array([-LOOP_LENGTH, 0.0, 0.0])

# task enum
TASKS_NAMES = ['a','b','c','d',]

MAZE_SOLVE_REST_TIME = 2.5

MAZE_Z_OFFSET = 0.05 # proper 0.05

FLAT_ANGLES = [0.0,np.pi,0.0]





# <><><><> MAZE TASKS <><><><>
def task_maze(handler,task_id, homo_dir, homo_name):
    print(f"Performing task: maze {task_id}")

    homo_path = os.path.join(homo_dir,homo_name)


    H = np.load(homo_path)
    print(f"Loaded homography ({str(homo_path)})")

    # home first
    handler.go_home()

    img = handler.grab_image()
    if img is None: return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    aruco_1_x, aruco_1_y, aruco_1_id, aruco_2_x, aruco_2_y, aruco_2_id = utils.detect_aruco(gray)

    aruco_1_x_world, aruco_1_y_world, w1 = np.matmul(H,[aruco_1_x, aruco_1_y, 1.0])
    aruco_2_x_world, aruco_2_y_world, w2 = np.matmul(H,[aruco_2_x, aruco_2_y, 1.0])


    # aruco dict, WORLD coords
    aruco_dict = {}

    aruco_dict[str(aruco_1_id)] = {}
    aruco_dict[str(aruco_2_id)] = {}

    aruco_dict[str(aruco_1_id)]['x'] = aruco_1_x_world / w1
    aruco_dict[str(aruco_1_id)]['y'] = aruco_1_y_world / w1

    aruco_dict[str(aruco_2_id)]['x'] = aruco_2_x_world / w2
    aruco_dict[str(aruco_2_id)]['y'] = aruco_2_y_world / w2

    dx = aruco_dict['2']['x'] - aruco_dict['1']['x']
    dy = aruco_dict['2']['y'] - aruco_dict['1']['y']


    maze_center_x = (aruco_dict[str(aruco_1_id)]['x']+aruco_dict[str(aruco_2_id)]['x'])/2
    maze_center_y = (aruco_dict[str(aruco_1_id)]['y']+aruco_dict[str(aruco_2_id)]['y'])/2
    maze_center_approach = [maze_center_x, maze_center_y,MAZE_APPROACH_HEIGHT]

    
    # calculate maze angle
    maze_angle = np.arctan2(dy,dx)
    maze_angle = (maze_angle + ((np.pi)/4)) % (2*np.pi)

    path_points_raw = MAZE_LIB[str(task_id)]()

    c, s = np.cos(maze_angle), np.sin(maze_angle)

    T_world_maze = np.eye(4)

    T_world_maze[:3,:3] = np.array(
    [
        [c,-s,0],
        [s,c,0],
        [0,0,1]
    ])
    
    T_world_maze[0,3] = maze_center_x
    T_world_maze[1,3] = maze_center_y
    T_world_maze[2,3] = MAZE_Z_OFFSET

    path_points = []

    for pt in path_points_raw:
        pt_homo = np.array([pt[0],pt[1],pt[2],1.0])

        pt_world_homo = T_world_maze @ pt_homo

        pt_new = pt_world_homo[:3]
        path_points.append(pt_new)

    for p_ in path_points:
        print(f"Path-points_processed {p_}")

    dense_points = utils.make_maze_dense(path_points)

    path_qs = handler.calculate_path_poses(dense_points,np.pi/3,task_id,FLAT_ANGLES,LOOP_VECTOR)


    #journey down
    for i,curr_q in enumerate(path_qs):
        #print(f"Attempting to move to q: {utils.q_to_degrees(curr_q)}")
        handler.robot.move_to_q(curr_q)
        
        handler.robot.wait_for_motion_stop()

    time.sleep(MAZE_SOLVE_REST_TIME)

    # journey back
    for curr_q in reversed(path_qs):
        handler.robot.move_to_q(curr_q)

        handler.robot.wait_for_motion_stop()
    
    print("Maze complete, returning home")

    handler.go_home()

    return


def task_homing(handler):
    print("Sending robot to home position...")
    handler.go_home()

def task_wave(handler):
    print("Performing wave sequence...")
    
    handler.move_relative_joints([0, 0, 0, 0, 0, np.pi/8])
    handler.move_relative_joints([0, 0, 0, 0, 0, -np.pi/4])
    handler.move_relative_joints([0, 0, 0, 0, 0, np.pi/8])
    

def task_find_homography(handler, save_dir_homo: Path,save_dir_imgs: Path,homo_name, sequence=None):
    # default sequences
    if sequence is None:
        pi = np.pi

        homo_above_z_offset = 0.3
        
        homo_center_93 = np.array([0.48,0.0,0.05])

        homo_center_97 = np.array([0.48,0.0,0.05])

        x_min_rel = -0.2 if handler.robot_number == 93 else -0.22
        x_max_rel = -0.02 if handler.robot_number == 93 else -0.09

        y_min_rel = -0.17
        y_max_rel = 0.17


        # homography sequence for CRS93
        sequence_93 = [
            # dx, dy are relative to the CENTER position (where we go after leveling the loop)
            # d_theta is the absolute wrist rotation (relative to 0)
            {'dx': x_min_rel, 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.1*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.2*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.3*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.4*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.5*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.6*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.7*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.8*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.9*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel, 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.1*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.2*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.3*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.4*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.5*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.6*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.7*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.8*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.9*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx': x_max_rel, 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.1*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.2*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.3*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.4*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.5*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.6*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.7*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.8*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.9*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx':x_min_rel, 'dy': y_max_rel, 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.1*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.2*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.3*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.4*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.5*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.6*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.7*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.8*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.9*(y_max_rel-y_min_rel), 'd_theta': 0},
        ]
        # homography sequence for CRS97
        sequence_97 = [
            # dx, dy are relative to the CENTER position (where we go after leveling the loop)
            # d_theta is the absolute wrist rotation (relative to 0)
            {'dx': x_min_rel, 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.33*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx': x_min_rel+0.66*(x_max_rel-x_min_rel), 'dy': y_min_rel, 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel, 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.25*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.50*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':x_max_rel, 'dy': y_min_rel+0.75*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx': x_max_rel, 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.33*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx': x_max_rel-0.66*(x_max_rel-x_min_rel), 'dy': y_max_rel, 'd_theta': 0},
            {'dx':x_min_rel, 'dy': y_max_rel, 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.25*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.50*(y_max_rel-y_min_rel), 'd_theta': 0},
            {'dx':(x_max_rel+x_min_rel)/2, 'dy': y_max_rel-0.75*(y_max_rel-y_min_rel), 'd_theta': 0},
        ]

    sequence = sequence_93 if handler.robot_number == 93 else sequence_97

    homo_center = homo_center_93 if handler.robot_number == 93 else homo_center_97 

    print(f"Starting homography calculation with {len(sequence)} points...")
    image_points = []
    world_points = []

    handler.go_home()
    handler.robot.wait_for_motion_stop()

    handler.set_position_angle_xyz(FLAT_ANGLES,homo_center[0], homo_center[1],homo_center[2]+homo_above_z_offset)

    
    print("\Moving to homography height")
    handler.set_position_angle_xyz(FLAT_ANGLES,homo_center[0], homo_center[1],homo_center[2])

    center_pose = handler.get_pose()

    if center_pose is None: return

    # store center position
    q_center = handler.robot.get_q()

    for i, step in enumerate(sequence):
        print(f"--- Point {i+1}/{len(sequence)} ---")
        
        target_pose = center_pose.copy()
        target_pose[0, 3] += step['dx']
        target_pose[1, 3] += step['dy']
        
        ik_sols = handler.robot.ik(target_pose)
        if len(ik_sols) == 0:
            print(f"Unreachable point: {step}")
            continue

        best_q = min(ik_sols, key=lambda q: np.linalg.norm(q - q_center))
        
        best_q[5] += -step['d_theta']
        
        handler.robot.move_to_q(best_q)
        handler.robot.wait_for_motion_stop()
        time.sleep(0.5)

        # capture a image
        img = handler.grab_image()
        if img is None: continue
        
        fname = f"point_{i}.png"
        save_path = os.path.join(save_dir_imgs, fname)
        cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        
        # detect image points
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        detected_pts = utils.find_circle(gray)
        image_points.append(detected_pts)
        
        # calculate the world points with the loop orientation in mind
        theta = step['d_theta']
        c, s = np.cos(theta), np.sin(theta)
        
        R_z = np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ])
        
        # Rotate the stick vector
        rotated_stick = R_z @ (-LOOP_VECTOR)
        
        wx = target_pose[0, 3] + rotated_stick[0]
        wy = target_pose[1, 3] + rotated_stick[1]
        
        #print(f"  Rotation: {np.degrees(theta):.0f}°")
        #print(f"  Stick Offset: ({rotated_stick[0]:.3f}, {rotated_stick[1]:.3f})")
        
        world_points.append([wx, wy])
        #print(f"World point calulcated as x:{wx}, y: {wy}")

    # calculate homography if we have enough points
    if len(image_points) >= 4:
        print("Computing Homography...")
        H, _ = cv2.findHomography(np.array(image_points), np.array(world_points))
        save_path = os.path.join(save_dir_homo, homo_name)
        np.save(save_path, H)
        print("Homography saved.")
        
    handler.go_home()
