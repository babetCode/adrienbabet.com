---
title: Kalman filter
label: page-kalman-filter
subtitle: "Estimating a changing state from noisy measurements"
# subject: "Kalman filter"
description: "The Kalman filter predicts the next state of a system and corrects the prediction with a measurement, weighting each by its uncertainty. This chapter builds it from the linear algebra and probabilities chapters, starting with the optimal gain."
---

A Kalman filter estimates the state of a system that changes over time from a series of noisy measurements. At each step it predicts the next state, then corrects the prediction with a measurement, weighting the two by how uncertain each one is. This chapter is being written, and it uses the [Linear algebra](#page-linear-algebra) and [Probabilities](#page-probabilities) chapters.

1. [Optimal Gain](#page-optimal-gain): the weight that blends two estimates with independent errors into the estimate with the smallest variance, in one dimension.
