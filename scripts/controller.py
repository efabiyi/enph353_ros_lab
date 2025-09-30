#!/usr/bin/env python3

import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
import cv2
import numpy as np
import matplotlib.pyplot as plt
plt.ion()


class Controller:

    def __init__(self):
        rospy.init_node('controller')
        rospy.on_shutdown(self.shutdown)


        self.bridge = CvBridge()
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.image_sub = rospy.Subscriber("robot/camera1/image_raw",Image,self.callback)

        # PID parameters
        self.Kp = 0.03
        self.Ki = 0.0
        self.Kd = 0.001
        self.speed = 2

        self.prev_error = 0
        self.integral = 0
        self.prev_time = rospy.Time.now()


    def callback(self,msg):
        try:
            cvImage = self.bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
        except CvBridgeError as e:
            rospy.logerr("CvBridge Error: %s", e)
            return

        gray = cv2.cvtColor(cvImage, cv2.COLOR_BGR2GRAY)


        height, width = gray.shape
        scan_row = int(height * 0.75)
        scan_height = 50


        lower_thresh = 100
        upper_thresh = 125
        mask = cv2.inRange(gray, lower_thresh, upper_thresh)

        roi = mask[scan_row:scan_row+scan_height, :]

        M = cv2.moments(roi)
        if M["m00"] > 0:
            cx = int(M["m10"]/M["m00"])
            error = cx - width//2 #error is the difference between our centroid position and the centre of our image

            control = self.pid_control(error)

            # Publish velocity commands
            self.publish_cmd(control)
        
        else:
            self.publish_cmd(None)

        # Show the display
        cv2.imshow("Centroid Comparison", cvImage)
        cv2.waitKey(1)

    def pid_control(self, error):
        current_time = rospy.Time.now()

        dt = (current_time - self.prev_time).to_sec()

        max_dt = 0.1   # max 100 ms
        min_dt = 0.001 # min 1 ms
        dt = max(min(dt, max_dt), min_dt)

        self.integral += error*dt

        if dt > 0 :
            derivative = (error - self.prev_error) / dt 
        else:
            derivative = 0

        control = self.Kp * error + self.Ki * self.integral + self.Kd * derivative

        self.prev_error = error
        self.prev_time = current_time

        return control

    def publish_cmd(self, control):
        twist = Twist()
        if control is not None:
            twist.linear.x = self.speed
            twist.angular.z = -control
        else:
            twist.linear.x = 0.0  # stop if line lost
            twist.angular.z = 0.0
        self.cmd_pub.publish(twist)

    
    def hist(self,roi_gray):
        hist = cv2.calcHist([roi_gray], [0], None, [256], [0, 256])
        # Plot using matplotlib
        plt.clf()  # clear previous frame
        plt.title("Grayscale Histogram")
        plt.xlabel("Pixel value")
        plt.ylabel("Frequency")
        plt.plot(hist)
        plt.xticks(np.arange(0, 256, 25))
        plt.grid(True, which='both', axis='both', color='gray', linestyle='--', linewidth=0.5)
        plt.pause(0.001)  # show non-blocking

    def shutdown(self):
        cv2.destroyAllWindows()
        

if __name__ == '__main__':
    lf = Controller()
    rospy.spin()

