"""
Recommendation Service - Calculate similarity and recommend books
=================================================================

This is the BRAIN of your app!

This service handles:
1. Taking detected book titles from images
2. Fetching metadata and generating embeddings
3. Comparing with user preferences using cosine similarity
4. Ranking books by match score
5. Returning top recommendations

The magic: Semantic similarity using embeddings!
"""

import numpy as np
from typing import List, Dict, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# Handle imports
import book_service
import preferences_service
from book_service import BookService
from preferences_service import PreferencesService


class RecommendationService:
    """Calculates book recommendations based on similarity"""
    
    def __init__(self):
        """Initialize the recommendation service"""
        print("🎯 Initializing Recommendation Service...")
        
        # Initialize services
        self.book_service = BookService()
        self.preferences_service = PreferencesService()
        
        # Load embedding model (same one used for preferences)
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        print("✅ Recommendation Service ready!\n")
    
    def get_recommendations(
        self, 
        detected_titles: List[str], 
        top_n: int = 5
    ) -> List[Dict]:
        """
        Get book recommendations from detected titles
        
        This is the MAIN function that ties everything together!
        
        Args:
            detected_titles: List of book titles detected from image
            top_n: Number of top recommendations to return (default 5)
            
        Returns:
            List of recommendations with similarity scores, sorted by score
            
        Example return:
        [
            {
                'title': 'The Hobbit',
                'author': 'J.R.R. Tolkien',
                'similarity_score': 0.78,
                'match_percentage': 78,
                'matched_with': 'Harry Potter',  # User's book it matched
                'summary': '...',
                'genres': 'Fantasy'
            },
            ...
        ]
        """
        print(f"\n{'='*70}")
        print("🎯 GENERATING RECOMMENDATIONS")
        print(f"{'='*70}\n")
        
        print(f"📚 Detected books from image: {len(detected_titles)}")
        for i, title in enumerate(detected_titles, 1):
            print(f"   {i}. {title}")
        print()
        
        # Step 1: Load user preferences
        print("📖 Loading your favorite books...")
        user_preferences = self.preferences_service.get_preference_embeddings()
        
        if not user_preferences:
            print("⚠️ No preferences found! Please add favorite books first.")
            return []
        
        print(f"✅ Found {len(user_preferences)} favorite books\n")
        
        # Step 2: Process detected books
        print("🔄 Processing detected books...\n")
        detected_books_data = self._process_detected_books(detected_titles)
        
        if not detected_books_data:
            print("❌ No valid books to compare")
            return []
        
        print(f"✅ Processed {len(detected_books_data)} books\n")
        
        # Step 3: Calculate similarities
        print("🧮 Calculating similarity scores...\n")
        recommendations = self._calculate_similarities(
            detected_books_data,
            user_preferences
        )
        
        # Step 4: Rank and return top N
        recommendations = sorted(
            recommendations, 
            key=lambda x: x['similarity_score'], 
            reverse=True
        )[:top_n]
        
        # Display results
        print(f"\n{'='*70}")
        print(f"✨ TOP {len(recommendations)} RECOMMENDATIONS FOR YOU!")
        print(f"{'='*70}\n")
        
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. 📖 {rec['title']}")
            print(f"   Author: {rec['author']}")
            print(f"   Match: {rec['match_percentage']}% (similar to '{rec['matched_with']}')")
            print(f"   Genres: {rec['genres']}")
            print()
        
        print(f"{'='*70}\n")
        
        return recommendations
    
    def _process_detected_books(self, titles: List[str]) -> List[Dict]:
        """
        Fetch metadata and generate embeddings for detected books
        
        Args:
            titles: List of book titles
            
        Returns:
            List of dicts with book data and embeddings
        """
        books_data = []
        
        for title in titles:
            print(f"   Processing: '{title}'...")
            
            # Fetch metadata
            metadata = self.book_service.search_book(title)
            
            if not metadata:
                print(f"      ⚠️ Could not fetch metadata")
                continue
            
            # Create embedding text
            embedding_text = self.book_service.create_embedding_text(metadata)
            
            # Generate embedding
            embedding = self.embedding_model.encode(embedding_text)
            
            # Store everything
            books_data.append({
                'title': metadata['title'],
                'author': metadata['author'],
                'summary': metadata['summary'],
                'genres': metadata['genres'],
                'page_count': metadata['page_count'],
                'published_year': metadata['published_year'],
                'embedding': embedding
            })
            
            print(f"      ✅ Embedded")
        
        return books_data
    
    def _calculate_similarities(
        self,
        detected_books: List[Dict],
        user_preferences: List[Tuple]
    ) -> List[Dict]:
        """
        Calculate similarity between detected books and user preferences
        
        Uses cosine similarity on embeddings!
        
        Args:
            detected_books: Books detected from image (with embeddings)
            user_preferences: User's favorite books (with embeddings)
            
        Returns:
            List of books with similarity scores
        """
        recommendations = []
        
        for book in detected_books:
            book_embedding = np.array(book['embedding']).reshape(1, -1)
            
            # Compare with ALL user preferences, find best match
            best_similarity = 0
            best_match_title = ""
            
            for pref_metadata, pref_embedding in user_preferences:
                pref_embedding_array = np.array(pref_embedding).reshape(1, -1)
                
                # Calculate cosine similarity
                similarity = cosine_similarity(
                    book_embedding, 
                    pref_embedding_array
                )[0][0]
                
                # Track best match
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_title = pref_metadata['title']
            
            # Convert to percentage
            match_percentage = int(best_similarity * 100)
            
            print(f"   📊 {book['title']}")
            print(f"      Best match: {best_match_title} ({match_percentage}%)")
            
            # Add to recommendations
            recommendations.append({
                'title': book['title'],
                'author': book['author'],
                'summary': book['summary'],
                'genres': book['genres'],
                'page_count': book['page_count'],
                'published_year': book['published_year'],
                'similarity_score': best_similarity,
                'match_percentage': match_percentage,
                'matched_with': best_match_title
            })
        
        return recommendations
    
    def recommend_single_book(self, book_title: str) -> Dict:
        """
        Get recommendation for a single book
        
        Useful for quick testing!
        
        Args:
            book_title: Single book title
            
        Returns:
            Recommendation dict with similarity score
        """
        recommendations = self.get_recommendations([book_title], top_n=1)
        return recommendations[0] if recommendations else None


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    """
    Test the recommendation service
    
    Usage: python services/recommendation_service.py
    """
    print("="*70)
    print("🎯 TESTING RECOMMENDATION SERVICE")
    print("="*70)
    print()
    
    # Create service
    service = RecommendationService()
    
    # Test with some book titles
    print("📝 Scenario: User has Harry Potter and The Hobbit as favorites")
    print("📸 Detected books: Percy Jackson, 1984, Never Let Me Go")
    print()
    
    # Simulate detected books from image
    detected_books = [
        "Percy Jackson and the Lightning Thief",
        "1984",
        "Never Let Me Go"
    ]
    
    # Get recommendations
    recommendations = service.get_recommendations(detected_books, top_n=3)
    
    # Show actual similarity scores
    if recommendations:
        print("\n" + "="*70)
        print("📊 ACTUAL SIMILARITY SCORES")
        print("="*70)
        for rec in recommendations:
            print(f"\n📖 {rec['title']}")
            print(f"   Matched with: {rec['matched_with']}")
            print(f"   Similarity Score: {rec['similarity_score']:.4f}")
            print(f"   Match Percentage: {rec['match_percentage']}%")
            print(f"   Genres: {rec['genres']}")
        print("\n" + "="*70)
        print("💡 Higher scores = More similar themes, genres, and writing style!")
        print("="*70)
    else:
        print("\n⚠️ No recommendations generated. Check if you have preferences saved!")

