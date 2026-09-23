import pytest
from src.crowd.density import calculate_density, calculate_capacity_utilization, calculate_density_change

def test_density_math():
    assert calculate_density(100, 200.0) == 0.5
    assert calculate_density(0, 200.0) == 0.0
    assert calculate_density(100, 0.0) == 0.0

def test_capacity_utilization():
    assert calculate_capacity_utilization(150, 200) == 75.0
    assert calculate_capacity_utilization(200, 200) == 100.0
    assert calculate_capacity_utilization(0, 200) == 0.0

def test_density_change():
    history = [(1.0, 100), (6.0, 150)]
    delta, rate = calculate_density_change(history)
    assert delta == 50.0
    assert rate == 10.0
