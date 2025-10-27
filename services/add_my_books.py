"""
Quick script to add your favorite books
"""
import preferences_service
from preferences_service import PreferencesService

# Create service
service = PreferencesService()

# Add your favorite books here!
my_favorites = [
    "Harry Potter and the Sorcerer's Stone",
    "The Hobbit",
    # Add more books you like:
    "Percy Jackson",
    "The Hunger Games",
    "1984",
]

print("📚 Adding your favorite books...\n")

for book in my_favorites:
    service.add_preference(book)

print("\n✅ All done! Your preferences are saved!")
print("\nRun: python services/recommendation_service.py")

