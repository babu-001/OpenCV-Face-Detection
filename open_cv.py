# -*- coding: utf-8 -*-
"""
Created on Mon Apr 20 08:22:33 2026

@author: ADMIN
"""
import cv2
Front_face_dector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')

img = cv2.imread(r"C:\Babu\demo 2\Deep_Learning\train_data\vijay_images\1776136306502.jpg")

cv2.imshow("image", img)
cv2.waitKey(2000)   # press any key here
cv2.destroyAllWindows()

Gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow("Gray", Gray_img)
cv2.waitKey(2000)
cv2.destroyAllWindows()

faces = Front_face_dector.detectMultiScale(Gray_img, 1.1, 4)

if len(faces) > 0:
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

cv2.imshow("Vijay Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

