"""
Preferences Service - Save and manage user's favorite books with embeddings
===========================================================================

This service handles:
1. Adding books to user's favorites
2. Generating embeddings for each book
3. Saving preferences to JSON file
4. Loading preferences from file
5. Removing books from favorites

The saved data will be used to compare against detected books from images!
"""

import json
import os
import book_service
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
from book_service import BookService


class PreferencesService:
    """Manages user book preferences with embeddings"""
    
    def __init__(self, data_file: str = "data/preferences.json"):
        """
        Initialize the preferences service
        
        Args:
            data_file: Path to JSON file where preferences are stored
        """
        self.data_file = data_file
        self.book_service = BookService()
        
        # Load the embedding model (will be reused for all books)
        print("📥 Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding model loaded!\n")
        
        # Ensure data directory exists
        os.makedirs(os.path.dirname(self.data_file), exist_ok=True)
    
    def add_preference(self, book_title: str) -> Optional[Dict]:
        """
        Add a book to user's favorites
        
        This is the MAIN function users will call!
        
        Steps:
        1. Search for book metadata (Google Books)
        2. Create text for embedding
        3. Generate embedding vector
        4. Save to preferences file
        
        Args:
            book_title: Title of the book to add
            
        Returns:
            Dictionary with book info and embedding, or None if failed
        """
        print(f"\n{'='*60}")
        print(f"➕ Adding '{book_title}' to preferences...")
        print(f"{'='*60}")
        
        # Step 1: Fetch book metadata
        book_metadata = self.book_service.search_book(book_title)
        
        if not book_metadata:
            print(f"❌ Could not find book: {book_title}")
            return None
        
        # Step 2: Create text for embedding
        embedding_text = self.book_service.create_embedding_text(book_metadata)
        
        print(f"🔄 Generating embedding for '{book_metadata['title']}'...")
        
        # Step 3: Generate embedding (convert text to vector)
        embedding = self.embedding_model.encode(embedding_text)
        
        # Convert numpy array to list (so it can be saved as JSON)
        embedding_list = embedding.tolist()
        
        print(f"✅ Generated embedding with {len(embedding_list)} dimensions")
        
        # Step 4: Create preference entry
        preference = {
            'id': self._generate_id(book_metadata['title']),
            'title': book_metadata['title'],
            'author': book_metadata['author'],
            'summary': book_metadata['summary'],
            'genres': book_metadata['genres'],
            'page_count': book_metadata['page_count'],
            'published_year': book_metadata['published_year'],
            'embedding': embedding_list,
            'embedding_text': embedding_text  # Store for reference
        }
        
        # Step 5: Save to file
        self._save_preference(preference)
        
        print(f"💾 Saved to preferences!")
        print(f"{'='*60}\n")
        
        return preference
    
    def remove_preference(self, book_id: str) -> bool:
        """
        Remove a book from preferences
        
        Args:
            book_id: ID of the book to remove
            
        Returns:
            True if removed, False if not found
        """
        preferences = self.load_preferences()
        
        # Filter out the book with matching ID
        new_preferences = [p for p in preferences if p['id'] != book_id]
        
        if len(new_preferences) == len(preferences):
            print(f"❌ Book with ID '{book_id}' not found")
            return False
        
        # Save updated preferences
        self._save_all_preferences(new_preferences)
        print(f"✅ Removed book from preferences")
        return True
    
    def load_preferences(self) -> List[Dict]:
        """
        Load all saved preferences from file
        
        Returns:
            List of preference dictionaries
        """
        if not os.path.exists(self.data_file):
            return []
        
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                preferences = json.load(f)
            return preferences
        except Exception as e:
            print(f"❌ Error loading preferences: {e}")
            return []
    
    def get_preference_embeddings(self) -> List[tuple]:
        """
        Get all preference embeddings for similarity comparison
        
        Returns:
            List of tuples: (book_metadata, embedding_vector)
        """
        preferences = self.load_preferences()
        
        result = []
        for pref in preferences:
            # Extract metadata (without embedding)
            metadata = {
                'id': pref['id'],
                'title': pref['title'],
                'author': pref['author'],
                'genres': pref['genres']
            }
            # Get embedding as numpy array
            embedding = pref['embedding']
            
            result.append((metadata, embedding))
        
        return result
    
    def clear_all_preferences(self):
        """Clear all saved preferences (useful for testing)"""
        self._save_all_preferences([])
        print("🗑️ All preferences cleared")
    
    def _save_preference(self, preference: Dict):
        """Add a preference to the file (internal method)"""
        preferences = self.load_preferences()
        
        # Check if book already exists
        existing_ids = [p['id'] for p in preferences]
        if preference['id'] in existing_ids:
            print(f"⚠️ Book already in preferences, updating...")
            preferences = [p for p in preferences if p['id'] != preference['id']]
        
        # Add new preference
        preferences.append(preference)
        
        # Save to file
        self._save_all_preferences(preferences)
    
    def _save_all_preferences(self, preferences: List[Dict]):
        """Save entire preferences list to file (internal method)"""
        try:
            with open(self.data_file, 'w', encoding='utf-8') as f:
                json.dump(preferences, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"❌ Error saving preferences: {e}")
    
    def _generate_id(self, title: str) -> str:
        """Generate a simple ID from book title (internal method)"""
        # Simple ID: lowercase, replace spaces with dashes
        return title.lower().replace(' ', '-').replace("'", '')
    
    def display_preferences(self):
        """Display all saved preferences in a nice format"""
        preferences = self.load_preferences()
        
        if not preferences:
            print("📚 No preferences saved yet!")
            return
        
        print("\n" + "="*70)
        print(f"📚 YOUR FAVORITE BOOKS ({len(preferences)} books)")
        print("="*70)
        
        for i, pref in enumerate(preferences, 1):
            print(f"\n{i}. {pref['title']}")
            print(f"   Author: {pref['author']}")
            print(f"   Genres: {pref['genres']}")
            print(f"   Pages: {pref['page_count']}")
            print(f"   Embedding: {len(pref['embedding'])} dimensions")
        
        print("\n" + "="*70 + "\n")


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    """
    Test the PreferencesService
    
    Usage: python services/preferences_service.py
    """
    print("="*70)
    print("💾 TESTING PREFERENCES SERVICE")
    print("="*70)
    print()
    
    # Create service
    service = PreferencesService()
    
    # Clear any existing preferences (for clean test)
    service.clear_all_preferences()
    
    # Add some favorite books
    print("\n🎯 ADDING FAVORITE BOOKS...\n")
    
    test_books = [
        "Harry Potter and the Sorcerer's Stone",
        "The Hobbit",
    ]
    
    for book in test_books:
        service.add_preference(book)
    
    # Display all preferences
    service.display_preferences()
    
    # Show the embedding data structure
    print("\n🔍 INSPECTING SAVED DATA...\n")
    embeddings = service.get_preference_embeddings()
    
    for metadata, embedding in embeddings:
        print(f"📖 {metadata['title']}")
        print(f"   Embedding length: {len(embedding)}")
        print(f"   First 5 values: {embedding[:5]}")
        print()
    
    print("✅ Test complete! Check 'data/preferences.json' to see the saved data!")

