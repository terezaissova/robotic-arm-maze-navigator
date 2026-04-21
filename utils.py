import numpy as np
import cv2
import os
#from scipy.interpolate import splprep, splev
# robot number
ROBOT_NUMBER = 93

JOINT_LIMITS_deg = [175,90,110,180,105,180]

JOINT_LIMITS_rad = []
for j_l in JOINT_LIMITS_deg:
    JOINT_LIMITS_rad.append(np.radians(j_l))


# robot import
if ROBOT_NUMBER == 93:
    from ctu_crs import CRS93 as RobotClass
elif ROBOT_NUMBER == 97:
    from ctu_crs import CRS97 as RobotClass
else:
    print("Invalid robot number. select 93/97 in utils.py")
    quit()

class RobotHandler:
    def __init__(self, hard_home=False):
        self.robot = RobotClass()
        self.robot.reset_motors()
        self.robot_number = ROBOT_NUMBER
        self.joint_limits = JOINT_LIMITS_rad

        print(f"Initializing robot (Hard Home: {hard_home})...")
        try:
            self.robot.initialize(home=hard_home)
        except Exception as e:
            print(f"Error during initialization: {e}")
            raise e

    def get_pose(self):
        """Returns the current 4x4 matrix pose."""
        return self.robot.fk(self.robot.get_q())

    def set_rotation(self,angles):
        start_pose = self.get_pose()

        self_rotation = start_pose[:3,:3]

        cx = np.cos(angles[0])
        sx = np.sin(angles[0])

        cy = np.cos(angles[1])
        sy = np.sin(angles[1])

        cz = np.cos(angles[2])
        sz = np.sin(angles[2])

        R_x = np.array(
            [
                [1,0,0],
                [0,cx,-sx],
                [0,sx,cx]
            ]
        )
        R_y = np.array(
            [
                [cy,0,sy],
                [0,1,0],
                [-sy,0,cy]
            ]
        )
        R_z = np.array(
            [
                [cz,-sz,0],
                [sz,cz,0],
                [0,0,1]
            ]
        )

        R_total = R_x @ R_y @ R_z

        
        goal_pose = start_pose.copy()
        goal_pose[:3,:3] = R_total

        self.move_to_ik(goal_pose)

        return R_total

   

    def move_absolute_xyz(self, x=-666.0, y=-666.0, z=-666.0):
        q0 = self.robot.get_q()
        current_pose = self.robot.fk(q0)
        
        goal_x = x if x > -500.0 else current_pose[0, 3]
        goal_y = y if y > -500.0 else current_pose[1, 3]
        goal_z = z if z > -500.0 else current_pose[2, 3]


        # Add offset to translation vector
        target_pose = current_pose.copy()
        target_pose[:3, 3] = np.array([goal_x, goal_y, goal_z])
        
        # Solve IK
        ik_sols = self.robot.ik(target_pose)
        if len(ik_sols) == 0:
            print(f"IK Error: Cannot reach position ({goal_x}, {goal_y}, {goal_z})")
            return None

        closest_solution = min(ik_sols, key=lambda q: np.linalg.norm(q - q0))
        self.robot.move_to_q(closest_solution)
        self.robot.wait_for_motion_stop()
        
        return target_pose


    def move_relative_xyz(self, dx=0.0, dy=0.0, dz=0.0):
        """
        Moves the robot end-effector relative to current position.
        Return: 4x4 Pose if succes, else None
        """
        q0 = self.robot.get_q()
        current_pose = self.robot.fk(q0)
        
        # Add offset to translation vector
        target_pose = current_pose.copy()
        target_pose[:3, 3] += np.array([dx, dy, dz])
        
        # Solve IK
        ik_sols = self.robot.ik(target_pose)
        if len(ik_sols) == 0:
            print(f"IK Error: Cannot reach relative offset ({dx}, {dy}, {dz})")
            return None

        closest_solution = min(ik_sols, key=lambda q: np.linalg.norm(q - q0))
        self.robot.move_to_q(closest_solution)
        self.robot.wait_for_motion_stop()
        
        return target_pose

    def move_relative_joints(self, joint_offsets):
        """
        Moves joints relative to current configuration.
        joint_offsets: list or array of 6 floats (radians)
        """
        q = self.robot.get_q()
        target_q = q + np.array(joint_offsets)
        self.robot.move_to_q(target_q)
        self.robot.wait_for_motion_stop()
    
    def move_linear_to(self, target_pose, max_step_size=0.010, max_angle_step=np.pi/18):
        start_pose = self.get_pose()


        start_pos = start_pose[:3, 3]
        end_pos = target_pose[:3, 3]

        print(f"interpolate from {start_pos[0]},{start_pos[1]},{start_pos[2]} to {end_pos[0]},{end_pos[1]},{end_pos[2]}")

        start_rot = start_pose[:3, :3]
        end_rot = target_pose[:3, :3]

        relative_rot = R_rel = start_rot.T @ end_rot

        rvec_rel, _ = cv2.Rodrigues(R_rel)

        print(f"{end_pos}, ------- {start_pos}")
        dist_xyz = np.linalg.norm(end_pos - start_pos)
        angle_total = np.linalg.norm(rvec_rel)
        

        print(f"max step size {max_step_size}, dist {dist_xyz}")
        steps_dist = int(np.ceil(dist_xyz / max_step_size))
        steps_angle = int(np.ceil(angle_total / max_angle_step))

        # minimum 3 steps
        steps = max(steps_dist,steps_angle,3)

        print(f"Generating {steps} steps (Dist: {dist_xyz:.3f}m, Angle: {np.degrees(angle_total):.1f}°)")

        q_current = self.robot.get_q()

        for i in range(1, steps + 1):
            t = i / steps
            
            # position interpolation
            curr_pos = start_pos + t * (end_pos - start_pos)
            
            # rotation interpolation
            rvec_step = rvec_rel * t
            
            # convert back to step
            R_step, _ = cv2.Rodrigues(rvec_step)
            
            # applz rotation
            curr_rot = start_rot @ R_step
            
            # construct pose matrix
            step_pose = np.eye(4)
            step_pose[:3, :3] = curr_rot
            step_pose[:3, 3] = curr_pos
            
            closest_solution = self.move_to_ik(step_pose)
            if closest_solution is None:
                print(f"IK unable at step{i}")
                return False
                
            q_current = closest_solution 
        return True


    def move_to_ik(self, target_pose):

        ik_sols = self.robot.ik(target_pose)
        if len(ik_sols) == 0:
            print(f"IK Error: Cannot reach requested position")
            return None

        q0 = self.robot.get_q()

        closest_solution = min(ik_sols, key=lambda q: np.linalg.norm(q - q0))
        self.robot.move_to_q(closest_solution)
        self.robot.wait_for_motion_stop()
        
        return closest_solution

    def set_position_angle_xyz(self,angles,x,y,z):

        rotation_matrix = get_rotation_matrix(angles)
        

        goal_pose = np.eye(4)
        goal_pose[:3,:3] = rotation_matrix

        goal_pose[0,3] = x
        goal_pose[1,3] = y
        goal_pose[2,3] = z

        print(goal_pose)

        self.move_to_ik(goal_pose)

    def go_home(self):
        self.robot.move_to_q(self.robot.q_home)
        self.robot.wait_for_motion_stop()

    def grab_image(self):
        return self.robot.grab_image()

    def close(self):
        self.robot.close()

    def calculate_path_poses(self, path_points, max_angle_dev=np.pi/3, maze_id='A',FLAT_ANGLES=[0.0,-np.pi,0.0],loop_offset_local = [-0.135,0.0,0.0]):
        # return a list of q !
        poses = []
        p_ref = [0.2,0.0,0.4]

        approach_pose = np.eye(4)
        approach_pose[:3,:3] = get_rotation_matrix(FLAT_ANGLES)
        approach_pose[:3,3] = np.array([path_points[0][0],path_points[0][1],path_points[0][2]+0.02])

        approach_q_iks = self.robot.ik(get_flange_pose_from_loop(approach_pose,loop_offset_local))
        approach_q = min(approach_q_iks, key=lambda q: np.linalg.norm(q - self.robot.get_q()))

        maze_ik = []

        for i in range(len(path_points)): 
            last_point_flag = False
            first_point_flag = False
            if i == 0:
                first_point_flag = True
            if i == len(path_points) - 1:
                z_axis = np.array([0.0,0.0,-1.0])
                tangent = z_axis 
                p_curr = path_points[i]
                last_point_flag = True
                norm = 1.0
        
            else:
                p_curr = path_points[i]
                p_next = path_points[i+1]
                tangent = p_next - p_curr
                norm = np.linalg.norm(tangent)

            p_ref[2] = max(p_curr[2], p_ref[2])
            ref_tangent = p_ref - p_curr
            ref_norm = np.linalg.norm(ref_tangent)
            ref_normed = ref_tangent/ref_norm

            z_axis_tangent = tangent / norm
            z_axis =  np.array([0.0,0.0,-1.0])
            z_axis /= np.linalg.norm(z_axis)
            x_axis = (ref_normed - (np.dot(ref_normed, z_axis) * z_axis))
            x_norm = np.linalg.norm(x_axis)
            x_axis /= x_norm
            y_axis = np.cross(z_axis, x_axis)
            y_axis /= np.linalg.norm(y_axis)
            
            R = np.column_stack((x_axis, y_axis, z_axis))
    
            # build pose
            pose = np.eye(4)
            pose[:3, :3] = R
            pose[:3, 3] = p_curr
            
            ik_sols_accumulator = []

            ik_sols = self.robot.ik(get_flange_pose_from_loop(pose,loop_offset_local))
            for ik_sol in ik_sols:
                if self.is_in_joint_limits(ik_sol):
                    ik_sols_accumulator.append(ik_sol)

            if len(ik_sols_accumulator) == 0:
                for x_axis_option in generate_possible_x_from_z(x_axis,z_axis):
                    y_axis = np.cross(z_axis, x_axis_option)
                    y_axis /= np.linalg.norm(y_axis)
                    R = np.column_stack((x_axis_option, y_axis, z_axis))
                    pose_opt = np.eye(4)
                    pose_opt[:3, :3] = R    
                    pose_opt[:3, 3] = p_curr  

                    ik_sols = self.robot.ik(get_flange_pose_from_loop(pose_opt,loop_offset_local))

                    if len(ik_sols) != 0:
                        for ik_sol in ik_sols:
                            if self.is_in_joint_limits(ik_sol):
                                ik_sols_accumulator.append(ik_sol)

                    #wiggle z
                if  not last_point_flag and len(ik_sols_accumulator) == 0:
                    for z_axis_option in generate_possible_z_from_xy(x_axis, y_axis,z_axis):
                        if abs(get_angle_between_vectors(z_axis_tangent,z_axis_option)) > np.pi/3:
                            continue
                        x_axis_curr_ref = (ref_normed - (np.dot(ref_normed, z_axis_option) * z_axis_option))
                        for x_axis_option in generate_possible_x_from_z(x_axis_curr_ref, z_axis_option):
                            #print(f"x_tried {x_axis_option}, z was {z_axis_option}, scalar {np.dot(x_axis_option,z_axis_option)}")
                            y_axis = np.cross(z_axis_option, x_axis_option)
                            y_axis /= np.linalg.norm(y_axis)
                            R = np.column_stack((x_axis_option, y_axis, z_axis_option))
                            pose_opt = np.eye(4)
                            pose_opt[:3, :3] = R    
                            pose_opt[:3, 3] = p_curr 

                            ik_sols = self.robot.ik(get_flange_pose_from_loop(pose_opt,loop_offset_local))
                            
                            if len(ik_sols) != 0:
                                for ik_sol in ik_sols:
                                    if self.is_in_joint_limits(ik_sol):
                                        ik_sols_accumulator.append(ik_sol)
                            else:
                                pass
                                #print("Found no solution even with z variation")

            if (len(ik_sols_accumulator)) != 0:
                if first_point_flag:
                    q0 = approach_q
                    closest_ik = min(ik_sols_accumulator, key=lambda q: np.linalg.norm(q - q0))
                    first_point_flag = False
                else:    
                    closest_ik = min(ik_sols_accumulator, key=lambda q: 1*(np.linalg.norm(q - maze_ik[-1]))
                                                                        +
                                                                        2*np.linalg.norm(
                                                                        self.robot.fk(q)[:3,0]
                                                                        -
                                                                        self.robot.fk(maze_ik[-1])[:3,0])
                                                                        )
                
                maze_ik.append(closest_ik)
            else:
                print("---------------------WARNING------------------")
                print(f"Ik not found for step {i}")
                print("Robot will proceed to the last reachable point")
                break
            
        return maze_ik
    
    def is_in_joint_limits(self,q):
        for i,q_i in enumerate(q):
            if not (-self.joint_limits[i] < q_i < self.joint_limits[i]):
                return False
        return True

    
def make_maze_dense(path_points,steps=2):
    dense_points = []
    for i in range(len(path_points)-1):
        p_curr = path_points[i]
        p_next = path_points[i+1]
        maze_dir = p_next-p_curr
        for i in range(steps):
            dense_points.append(p_curr + (i/steps) * maze_dir)
    dense_points.append(path_points[-1])
    return dense_points


def get_angle_between_vectors(v1,v2):
    v1_u = v1/np.linalg.norm(v1)
    v2_u = v2/np.linalg.norm(v2)
    return np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))               
                    
def generate_possible_x_from_z(x_axis, z_axis):
    x_axis_list = []
    steps = 8

    x_axis = x_axis.copy()
    z_axis = z_axis.copy()

    max_angle = 2 * np.pi
    for i in range(steps):
        angle = (i/steps) * max_angle
        R = get_rotation_matrix_from_axis_angle(z_axis,angle)
        x_axis_new = R @ x_axis
        x_axis_new /= np.linalg.norm(x_axis_new)
        if x_axis_new[2] > 0:
            x_axis_list.append(x_axis_new.copy())
        #print(f"ang: {angle}, x_axis: {x_axis_new}")
    return x_axis_list

def generate_possible_z_from_xy(x_axis,y_axis,z_axis):
    z_axis_list = []
    steps = 4
    max_angle = np.pi/6
    
    x_axis = x_axis.copy()
    y_axis = y_axis.copy()
    z_axis = z_axis.copy()

    for i_x in range(steps):
        for i_y in range(steps):
            a_x = max_angle * (i_x/steps)
            a_y = max_angle * (i_y/steps)

            R_x = get_rotation_matrix_from_axis_angle(x_axis, a_x)
            R_y = get_rotation_matrix_from_axis_angle(y_axis, a_y)

            R = R_x @ R_y

            z_axis_new = R @ z_axis 
            z_axis_new /= np.linalg.norm(z_axis_new)
            z_axis_list.append(z_axis_new)
    return z_axis_list
    
                       
def q_to_degrees(q):
    q_w = q.copy()
    for i in range(len(q_w)-1):
        q_w[i] = np.degrees(q_w[i])
    return q_w
        




def detect_aruco(image):
    arucoDict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(arucoDict)
    corners, ids, rejected = detector.detectMarkers(image)

    aruco_centers = []

    fname = f"aruco_raw.png"
    save_path = os.path.join("imgs", fname)
    cv2.imwrite(save_path,image)

    if len(corners) == 2:
        # flatten the ArUco IDs list
        ids = ids.flatten()
        # loop over the detected ArUCo corners
        for (markerCorner, markerID) in zip(corners, ids):
            corners = markerCorner.reshape((4, 2))
            (topLeft, topRight, bottomRight, bottomLeft) = corners
            topRight = np.array([int(topRight[0]), int(topRight[1])])
            bottomRight = np.array([int(bottomRight[0]), int(bottomRight[1])])
            bottomLeft = np.array([int(bottomLeft[0]), int(bottomLeft[1])])
            topLeft = np.array([int(topLeft[0]), int(topLeft[1])])
            cv2.line(image, topLeft, topRight, (0, 255, 0), 2)
            cv2.line(image, topRight, bottomRight, (0, 255, 0), 2)
            cv2.line(image, bottomRight, bottomLeft, (0, 255, 0), 2)
            cv2.line(image, bottomLeft, topLeft, (0, 255, 0), 2)

            # center of the marker
            cX = int((topLeft[0] + bottomRight[0]) / 2.0)
            cY = int((topLeft[1] + bottomRight[1]) / 2.0)
            #print(cX,",",cY)
            aruco_centers.append([cX,cY])
            cv2.circle(image, (cX, cY), 4, (0, 0, 255), -1)
            # draw the ArUco marker ID on the image
            cv2.putText(image, str(markerID),
                (topLeft[0], topLeft[1] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 2)
            #print("ArUco marker ID: {}".format(markerID))
            # show the output image
            #cv2.imshow("Image", image)
            #cv2.waitKey(0)
            fname = f"aruco_annot.png"
            save_path = os.path.join("imgs", fname)
            cv2.imwrite(save_path, image)
    elif len(corners) == 1:
        # flatten the ArUco IDs list
        ids = ids.flatten()
        # loop over the detected ArUCo corners
        markerCorner = corners[0]
        markerID = ids[0]
        
        corners = markerCorner.reshape((4, 2))
        (topLeft, topRight, bottomRight, bottomLeft) = corners
        topRight = np.array([int(topRight[0]), int(topRight[1])])
        bottomRight = np.array([int(bottomRight[0]), int(bottomRight[1])])
        bottomLeft = np.array([int(bottomLeft[0]), int(bottomLeft[1])])
        topLeft = np.array([int(topLeft[0]), int(topLeft[1])])
        cv2.line(image, topLeft, topRight, (0, 255, 0), 2)
        cv2.line(image, topRight, bottomRight, (0, 255, 0), 2)
        cv2.line(image, bottomRight, bottomLeft, (0, 255, 0), 2)
        cv2.line(image, bottomLeft, topLeft, (0, 255, 0), 2)

        # center of the marker
        cX = int((topLeft[0] + bottomRight[0]) / 2.0)
        cY = int((topLeft[1] + bottomRight[1]) / 2.0)
        #print(cX,",",cY)
        aruco_centers.append([cX,cY])
        cv2.circle(image, (cX, cY), 4, (0, 0, 255), -1)
        # draw the ArUco marker ID on the image
        cv2.putText(image, str(markerID),
            (topLeft[0], topLeft[1] - 15), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 2)
        #print("ArUco marker ID: {}".format(markerID))

        # tl, tr, bl, br are topLeft, topRight, bottomLeft, bottomRight

        

        bl_to_br = bottomRight - bottomLeft
        tr_to_br = bottomRight - topRight

        sign_relative = 1
        if markerID == 1:
            sign_relative = 1
            origin_corner = bottomRight
        elif markerID == 2:
            sign_relative = -1
            origin_corner = topLeft
        else:
            print(f"unknown marker ID: {markerID}")
            return
        
        # vectors scaled to 37.5 mm
        bl_to_br_scaled = bl_to_br * ((37.5)/40.0) * sign_relative
        tr_to_br_scaled = tr_to_br *((37.5)/40.0) * sign_relative

        missing_aruco_center = (origin_corner + 1.4666 * bl_to_br_scaled + 1.4666 * tr_to_br_scaled)
        missing_aruco_center = missing_aruco_center.astype(int) 

        #print(missing_aruco_center)
        #print(type(missing_aruco_center[0]))

        aruco_centers.append([missing_aruco_center[0], missing_aruco_center[1]])
        missing_id = 3 - markerID
        ids = [markerID, missing_id]
        
        
        cv2.circle(image, (missing_aruco_center[0], missing_aruco_center[1]), 4, (0, 0, 255), -1)

        cv2.putText(image, str(missing_id),
        (missing_aruco_center[0] - 10, missing_aruco_center[1] - 10), cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (0, 255, 0), 2)

        # show the output image
        #cv2.imshow("Image", image)
        #cv2.waitKey(0)
        fname = f"aruco_annot.png"
        save_path = os.path.join("imgs", fname)
        cv2.imwrite(save_path, image)
    else:
        print("Error in Aruco Detection(Num of arucos is not 1 or 2)")
        return None
    
    # pixel coords, format cx, cy, id, cx, cy, id
    aruco_result = [aruco_centers[0][0], aruco_centers[0][1], ids[0], aruco_centers[1][0], aruco_centers[1][1], ids[1]]

    return aruco_result


def find_circle(image):
    circles = cv2.HoughCircles(image,cv2.HOUGH_GRADIENT,
        1.2,
        50,
        param1=120,
        param2=30,
        minRadius=20,
        maxRadius=250
        )

    circles = np.round(circles[0,:]).astype("int")
    x, y = circles[0][:2]

    #print(x,", ", y)
    return [x,y]


def pixel_to_world(u,v,H):
    point_pixel = np.array([u,v,1.0])

    point_world_homogeneous = np.dot(H,point_pixel)

    # normalize
    x = point_world_homogeneous[0] / point_world_homogeneous[2]
    y = point_world_homogeneous[1] / point_world_homogeneous[2]

    return x, y


def get_flange_pose_from_loop(loop_target_pose, loop_offset_local):

    R_world = loop_target_pose[:3, :3]

    offset_world = R_world @ np.array(loop_offset_local)
    
    flange_target_pose = loop_target_pose.copy()
    flange_target_pose[:3, 3] = loop_target_pose[:3, 3] - offset_world
    
    return flange_target_pose

def get_approach_pose(start_pose, approach_distance=0.10):

    approach_pose = start_pose.copy()
    
    tool_direction_vector = start_pose[:3, 2] 

    approach_pose[:3, 3] -= (tool_direction_vector * approach_distance)
    
    return approach_pose





def get_rotation_matrix(angles):

    cx = np.cos(angles[0])
    sx = np.sin(angles[0])

    cy = np.cos(angles[1])
    sy = np.sin(angles[1])

    cz = np.cos(angles[2])
    sz = np.sin(angles[2])

    R_x = np.array(
        [
            [1,0,0],
            [0,cx,-sx],
            [0,sx,cx]
        ]
    )
    R_y = np.array(
        [
            [cy,0,sy],
            [0,1,0],
            [-sy,0,cy]
        ]
    )
    R_z = np.array(
        [
            [cz,-sz,0],
            [sz,cz,0],
            [0,0,1]
        ]
    )

    R_total = R_x @ R_y @ R_z
    return R_total


def get_rotation_matrix_from_axis_angle(axis, angle_rad):
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-6:
        return np.eye(3)

    u = axis/ axis_norm
    ux, uy, uz = u

    K = np.array(
        [[0, -uz, uy],
        [uz, 0, -ux],
        [-uy, ux, 0],]
        )

    I = np.eye(3)

    R_offset = I + np.sin(angle_rad) * K + (1-np.cos(angle_rad)) * (K @ K)

    return R_offset

def rotate_towards_down(R_start, angle_rad, down_vector=np.array([0,0,-1])):
    current_z = R_start[:,2]

    rotation_axis = np.cross(current_z, down_vector)

    axis_norm = np.linalg.norm(rotation_axis)

    if axis_norm < 1e-6:
        return R_start

    R_offset = get_rotation_matrix_from_axis_angle(rotation_axis,angle_rad)

    R_new = R_offset @ R_start

    #print(f"returning rotation matrix for angles (xyz) {angles[0]},{angles[1]},{angles[2]}")
    return R_new

 ''' --old function--
     def calculate_path_poses(self, path_points, max_angle_dev=np.pi/3, maze_id='A',FLAT_ANGLES=[0.0,-np.pi,0.0]):
        poses = []

        p_ref = [0.0,0.0,0.2]
        
        for i in range(len(path_points)):
            
            if i == len(path_points) - 1:
                z_axis = poses[-1][:3,2]
                p_curr = path_points[i]
            else:
                p_curr = path_points[i]
                p_next = path_points[i+1]
                

                # get tangent vector
                tangent = p_next - p_curr
                norm = np.linalg.norm(tangent)

            p_ref[2] = max(p_curr[2], p_ref[2])
            ref_tangent = p_ref - p_curr
            ref_norm = np.linalg.norm(ref_tangent)
            ref_normed = ref_tangent/ref_norm

        # if norm < 1e-6:
        #     if len(poses) > 0:
        #         poses.append(poses[-1])
        #     continue
            
            z_axis = tangent / norm
            
            # project
            x_axis = (ref_normed - (np.dot(ref_normed, z_axis) * z_axis))
            
            # Normalize
            x_norm = np.linalg.norm(x_axis)
            if x_norm < 1e-6:
                # singularity
                x_axis = np.array([0, 0, 1]) - (np.dot([0,0,1], z_axis) * z_axis)
                x_axis /= np.linalg.norm(x_axis)
            else:
                x_axis /= x_norm

            # get remaining y axis
            y_axis = np.cross(z_axis, x_axis)
            y_axis /= np.linalg.norm(y_axis)
            
            R = np.column_stack((x_axis, y_axis, z_axis))
    
            # build pose
            pose = np.eye(4)
            pose[:3, :3] = R
            pose[:3, 3] = p_curr
            found = False
            ik_sols = self.robot.ik(pose)
            if len(ik_sols) == 0:
                print(f"IK error while calcualtion poses")

                for angle in [max_angle_dev/4,max_angle_dev/2,max_angle_dev]:
                    start_rot = pose[:3,:3].copy()
                    
                    new_rot = rotate_towards_down(start_rot,angle)

                    new_pose = pose.copy()
                    new_pose[:3,:3] = new_rot

                    ik_sols = self.robot.ik(new_pose)

                    if len(ik_sols) == 0:
                        print(f"IK error even for {angle} shift")
                    else:
                        pose = new_pose
                        found = True
                        break
                if not found and maze_id in ['A','B','C']:
                    print("IK not found, expect to not reach it")
                    new_pose = pose.copy()
                    new_pose[:3,:3] = get_rotation_matrix(FLAT_ANGLES)
                    
                    ik_sols = self.robot.ik(new_pose)

                    if len(ik_sols) == 0:
                        print("cannot solve ik even for flat angles")
                    else:
                        pose = new_pose
            poses.append(pose)
        return poses'''

