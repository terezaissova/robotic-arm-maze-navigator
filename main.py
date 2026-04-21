import argparse
from pathlib import Path
import tasks
from utils import RobotHandler
import os

# get main script location
SCRIPT_DIR = Path(__file__).parent.resolve()

parser = argparse.ArgumentParser()


parser = argparse.ArgumentParser()
parser.add_argument('--modes', nargs='+', required=True, choices=['home', 'homography', 'release', 'interactive', 'wave', 'w', 'h', 'g', 'r', 'info', 'rotate','task_a', 'a', 'task_b', 'b', 'task_c', 'c'])

parser.add_argument('--img_path', type=str, default="imgs", 
                    help="Folder to save images (relative to script)")

parser.add_argument('--homo_path', type=str, default="data", 
                    help="Folder to save homography (relative to script)")

parser.add_argument('--homo_name', type=str, default="homography_crs93.npy", 
                    help="Folder to retrieve homography (relative to script)")

parser.add_argument('--hard-init', action='store_true', 
                    help="Run hard calibration (takes time) - run only after powering on")

args = parser.parse_args()


homo_save_dir = os.path.join(SCRIPT_DIR, args.homo_path)
imgs_save_dir = os.path.join(SCRIPT_DIR, args.img_path)

homo_name = args.homo_name

robot_handler = RobotHandler(hard_home=args.hard_init)

try:
    for mode in args.modes:
        print(f"--- Starting Task: {mode} ---")
        
        if mode == 'home' or mode == 'h':
            tasks.task_homing(robot_handler)
            
        elif mode == 'homography' or mode == 'g':
            tasks.task_find_homography(robot_handler, homo_save_dir, imgs_save_dir, homo_name)
            
        elif mode == 'wave' or mode == 'w':
            tasks.task_wave(robot_handler)
            
        elif mode == 'release' or mode == 'r':
            robot_handler.robot.soft_home()
            robot_handler.robot.wait_for_motion_stop()
            robot_handler.robot.release()

        elif mode == 'info' or mode == 'i':
            print(robot_handler.get_pose())

        elif mode == 'rotate':
            angles = [0.0,np.pi/2,0.0]
            self.set_rotation(angles)

        elif mode == 'task_a' or mode == 'a':
            tasks.task_maze(robot_handler,'A',homo_save_dir,homo_name)

        elif mode == 'task_b' or mode == 'b':
            tasks.task_maze(robot_handler,'B',homo_save_dir,homo_name)

        elif mode == 'task_c' or mode == 'c':
            tasks.task_maze(robot_handler,'C',homo_save_dir,homo_name)


        elif mode == 'interactive':
            while True:
                cmd = input("Command (h=home, g=homography, w=wave, q=quit): ")
                if cmd == 'h':
                    tasks.task_homing(robot_handler)
                elif cmd == "w":
                    tasks.task_wave(robot_handler)
                elif cmd == 'g':
                    tasks.task_find_homography(robot_handler, args.homo_save_path)
                elif cmd == 'q':
                    break
            
        print(f"--- Finished Task: {mode} ---\n")

finally:
    print("Closing connection")
    robot_handler.close()
