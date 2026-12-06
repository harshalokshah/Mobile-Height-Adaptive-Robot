# Mobile Height-Adaptive Medical Robot

![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![Domain](https://img.shields.io/badge/Domain-Medical%20Robotics%20%26%20Mechatronics-blue)
![Vision](https://img.shields.io/badge/Vision-Intel%20RealSense%20D435i-informational)

## Project Overview

Modern hospitals increasingly rely on robotic manipulators and surgical hands to perform precision operations, yet these systems require a stable, mobile, and height-adaptive base capable of positioning and aligning them across varying bed heights and clinical environments.

This repository documents the mechanical design, structural validation, and computer-vision integration of a **Mobile Height-Adaptive Robot**. The platform combines a custom **2-DOF (Z–$\theta$) planetary gear and TR25 lead screw actuation mechanism** with a **mechanical disc brake locking system** and a slotted platform architecture for tool/manipulator pass-through. An **Intel RealSense D435i** depth camera provides autonomous alignment, body scanning, skeleton tracking, and triangulation-based facial feature detection.

---

## Key Mechanical & Actuation Systems

### 1. Height-Adaptive Lead Screw & Planetary Gear Drive

- **TR25 Lead Screw Actuation:** Engineered and sized to handle vertical clinical payloads with calculated thread geometry, pitch, and buckling safety margins.
- **Planetary Gear Transmission:** Provides compact, high-torque reduction to drive the vertical ($Z$) and rotational ($\theta$) degrees of freedom smoothly under load.
- **Slotted Platform Architecture:** Designed with a slotted disc/deck geometry to allow clean pass-through and mounting of robotic hands and surgical instruments during clinical handover.

### 2. Mechanical Disc Brake Locking System

- **Positive Height Locking:** Once the target operating height is reached, a high-friction mechanical disc brake engages to rigidly lock the elevation.
- **Zero-Backdrive Stability:** Isolates the motor and gear train from static surgical loads, eliminating drift or vibration during delicate procedures.

### 3. Structural Analysis & Validation (FEA)

- **Load & Geometry Calculations:** Analytical sizing of the lead screw, shaft diameters, and gear tooth stresses for clinical payload envelopes.
- **ANSYS Structural Verification:** Finite Element Analysis (FEA) performed across critical load cases, including:
  - Slotted disc bending and deflection under eccentric manipulator loads
  - Lead screw column buckling analysis at maximum extension
  - Torsional stress validation across the planetary drive and brake interface

---

## Computer Vision & Autonomous Alignment

Powered by an **Intel RealSense D435i** RGB-D camera, the vision pipeline enables safe human-robot interaction and autonomous positioning:

- **Body Scanning & Bed-Height Estimation:** Depth point-cloud processing scans the patient/bed profile to automatically compute the optimal working elevation.
- **Skeleton Recognition:** Real-time skeletal keypoint tracking enables intuitive, hands-free operator guidance and safe clinical collaboration.
- **Triangulation-Based Facial Feature Detection:** Geometric depth triangulation maps 3D facial landmarks accurately, improving patient/operator localization and orientation tracking.
- **Autonomous Alignment & Spatial Tracking:** Integrates depth feedback and fiducial (ArUco) spatial tracking to guide the mobile base into precise alignment with the operating zone.

---

## Tech Stack & Tools

| Domain | Tools & Technologies |
| :--- | :--- |
| **3D CAD & Mechanism Design** | SolidWorks, Custom 2-DOF Z-$\theta$ Planetary & TR25 Lead Screw Assembly |
| **Structural Validation** | ANSYS Mechanical (Static Structural, Buckling, Torsion FEA) |
| **Depth Sensing & Vision** | Intel RealSense D435i, Python, OpenCV, MediaPipe, ArUco Tracking |
| **Algorithms** | 3D Depth Triangulation, Skeleton Keypoint Tracking, Facial Landmark Detection |

---
      # Lead screw sizing, gear ratio, torque, and height geometry scripts
├── vision-pipeline/         # RealSense D435i scripts (skeleton tracking, triangulation, alignment)
└── docs/                    # Architecture diagrams, test logs, and project presentation
