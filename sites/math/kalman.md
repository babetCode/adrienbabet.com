---
title: Kalman filter
---

A Kalman filter estimates the state of a system that changes over time from a series of noisy measurements. At each step it predicts the next state, then corrects the prediction with a measurement, weighting the two by how uncertain each one is. This chapter is being written, and it uses the [Linear algebra](linalg.md) and [Probabilities](probabilities.md) chapters.

1. [Optimal Gain](kalman/optimal-gain.md): the weight that blends two estimates with independent errors into the estimate with the smallest variance, in one dimension.
