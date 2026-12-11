"""Dendritic networks that grow their own somata, dendrites and synapses by greedy least squares."""
from growing_dendrites.growth import Grower, ridge_fit
from growing_dendrites.network import Dendrite, DendriticNetwork, Limits, Soma

__all__ = ["Dendrite", "DendriticNetwork", "Grower", "Limits", "Soma", "ridge_fit"]
