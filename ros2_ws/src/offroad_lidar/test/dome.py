"""Flat ground intersections for the original OSDome profile and easy.usd mount."""
import numpy as np


def ground_returns(transform):
    # UsdGeom.XformCache.ComputeRelativeTransform(os_sensor, base_link), easy.usd
    transform.translation.x = 1.100074
    transform.translation.y = -.000624
    transform.translation.z = .391767
    transform.rotation.w = .59034599949
    transform.rotation.x = .11053536879
    transform.rotation.y = .79500784877
    transform.rotation.z = .08506499592
    elevation = np.deg2rad(np.repeat(np.linspace(0., 90., 128), 512).round(3))
    azimuth = np.deg2rad(np.tile((np.arange(512) * 360 / 512 + 180) % 360, 128).round(3))
    rays = np.column_stack((np.cos(elevation) * np.cos(azimuth),
                            np.cos(elevation) * np.sin(azimuth), np.sin(elevation)))
    # Last column of the USD row-vector rotation matrix.
    vertical = rays @ np.array([-.919854025, .265762904, -.288511095])
    down = vertical < 0
    ranges = -(.48874 + transform.translation.z) / vertical[down]
    valid = (ranges >= .5) & (ranges <= 200.)
    return rays[down][valid] * ranges[valid, None]
