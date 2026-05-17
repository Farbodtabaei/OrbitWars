"""
Quick ES test - 10 generations to validate the approach
"""
from train_es_strategic import train_with_es, evaluate_final_models

print("Quick ES Test - 10 generations")
print("="*80)
print()

# Train with smaller settings for quick test
network, best_network, best_fitness = train_with_es(
    initial_weights='strategic_nn_weights.pth',
    num_generations=10,
    population_size=20,  # Smaller population
    games_per_opponent=2,  # Fewer games
    sigma=0.05,
    learning_rate=0.02,
    save_every=5
)

print()
print("Quick test complete!")
print(f"Best fitness: {best_fitness*100:.1f}%")
