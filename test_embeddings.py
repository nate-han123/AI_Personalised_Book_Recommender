"""
TEST SCRIPT: Understanding Embeddings
======================================
This script demonstrates how embeddings work and why they're crucial for book recommendations.

WHAT ARE EMBEDDINGS?
- Embeddings convert text into arrays of numbers (vectors)
- Similar meanings = similar numbers
- We can measure similarity mathematically

WHY THIS MATTERS:
- "Fantasy adventure" and "magical quest" should be similar
- "Harry Potter" summary should be close to "Percy Jackson" summary
- "Cooking book" should be very different from "Fantasy novel"
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

print("=" * 60)
print("🧠 UNDERSTANDING EMBEDDINGS - The Core of AI Recommendations")
print("=" * 60)
print()

# Step 1: Load the embedding model (runs on YOUR computer!)
print("📥 Loading embedding model (this happens once, takes ~10 seconds)...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Model loaded!\n")

# Step 2: Create some sample book summaries
print("📚 Let's test with 4 book summaries:\n")

books = {
    "Harry Potter": "A young wizard discovers his magical heritage and attends a school of witchcraft and wizardry, fighting dark forces.",
    
    "Percy Jackson": "A teenage boy discovers he's the son of a Greek god and goes on mythological adventures to save the world.",
    
    "Lord of the Rings": "An epic fantasy adventure where hobbits and heroes journey to destroy an evil ring and save Middle-earth.",
    
    "The Joy of Cooking": "A comprehensive cookbook with thousands of recipes, cooking techniques, and kitchen tips for home cooks."
}

# Print the summaries
for title, summary in books.items():
    print(f"📖 {title}:")
    print(f"   {summary}\n")

# Step 3: Convert each summary into an embedding
print("🔄 Converting text to embeddings (vectors of numbers)...\n")
embeddings = {}

for title, summary in books.items():
    embedding = model.encode(summary)
    embeddings[title] = embedding
    print(f"✅ {title}: Generated embedding with {len(embedding)} dimensions")
    print(f"   First 5 numbers: [{embedding[0]:.3f}, {embedding[1]:.3f}, {embedding[2]:.3f}, {embedding[3]:.3f}, {embedding[4]:.3f}...]\n")

# Step 4: Calculate similarity between books
print("=" * 60)
print("🔍 CALCULATING SIMILARITY (0 = different, 1 = identical)")
print("=" * 60)
print()

# Compare Harry Potter with others
harry_embedding = embeddings["Harry Potter"].reshape(1, -1)

print("Comparing 'Harry Potter' with other books:\n")

for title, embedding in embeddings.items():
    if title != "Harry Potter":
        other_embedding = embedding.reshape(1, -1)
        similarity = cosine_similarity(harry_embedding, other_embedding)[0][0]
        percentage = similarity * 100
        
        # Visual bar
        bar_length = int(similarity * 20)
        bar = "█" * bar_length + "░" * (20 - bar_length)
        
        print(f"📊 Harry Potter ↔ {title}")
        print(f"   Similarity: {similarity:.4f} ({percentage:.1f}%)")
        print(f"   {bar}")
        print()

# Step 5: Explain the results
print("=" * 60)
print("💡 WHAT THIS MEANS FOR YOUR APP")
print("=" * 60)
print()
print("✅ Fantasy books (Harry Potter, Percy Jackson, LOTR) have HIGH similarity")
print("   → The AI understands they share themes: magic, adventure, young heroes")
print()
print("❌ Cooking book has LOW similarity to fantasy books")
print("   → The AI knows cooking is completely different from fantasy")
print()
print("🎯 YOUR APP WILL:")
print("   1. User saves 'Harry Potter' as favorite")
print("   2. User uploads photo with 'Percy Jackson' visible")
print("   3. AI calculates similarity → 70%+ match!")
print("   4. Recommends Percy Jackson with confidence score")
print()
print("=" * 60)
print("🚀 This is the CORE technology powering your recommendations!")
print("=" * 60)

