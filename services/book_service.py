"""
Book Service - Fetch book metadata from Google Books API
=========================================================

This service handles:
1. Searching for books by title
2. Extracting metadata (title, author, summary, genre, page count)
3. Preparing book data for embedding

Google Books API is FREE and doesn't require authentication for basic use!
"""

import requests
from typing import Dict, Optional, List

class BookService:
    """Handles fetching book information from Google Books API"""
    
    def __init__(self):
        self.base_url = "https://www.googleapis.com/books/v1/volumes"
    
    def search_book(self, title: str) -> Optional[Dict]:
        """
        Search for a book by title and return its metadata
        
        Args:
            title: Book title to search for
            
        Returns:
            Dictionary with book metadata or None if not found
            
        Example return:
        {
            'title': 'Harry Potter',
            'author': 'J.K. Rowling',
            'summary': 'A young wizard...',
            'genres': ['Fantasy', 'Young Adult'],
            'page_count': 309,
            'published_year': '1997',
            'thumbnail': 'https://...'
        }
        """
        try:
            print(f"🔍 Searching for book: '{title}'...")
            
            # Make API request to Google Books
            params = {
                'q': title,  # Query parameter
                'maxResults': 1  # We only need the top result
            }
            
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()  # Raise error for bad status codes
            
            data = response.json()
            
            # Check if we found any books
            if 'items' not in data or len(data['items']) == 0:
                print(f"❌ No results found for '{title}'")
                return None
            
            # Extract the first book result
            book_data = data['items'][0]['volumeInfo']
            
            # Parse and structure the data
            book_metadata = self._parse_book_data(book_data)
            
            print(f"✅ Found: {book_metadata['title']} by {book_metadata['author']}")
            return book_metadata
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Error fetching book data: {e}")
            return None
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            return None
    
    def _parse_book_data(self, book_data: Dict) -> Dict:
        """
        Parse raw Google Books data into our structured format
        
        This method extracts and cleans the data we need
        """
        # Extract title
        title = book_data.get('title', 'Unknown Title')
        
        # Extract author(s) - Google Books returns authors as a list
        # Each item in the list is ONE complete author name (e.g., "J.K. Rowling")
        # If multiple authors, we join them: "Author 1, Author 2"
        authors = book_data.get('authors', ['Unknown Author'])
        author = ', '.join(authors)  # Join multiple authors with comma
        
        # Extract description/summary
        summary = book_data.get('description', 'No summary available')
        
        # Extract categories/genres
        categories = book_data.get('categories', ['General'])
        genres = ', '.join(categories)
        
        # Extract page count
        page_count = book_data.get('pageCount', 0)
        
        # Extract published year
        published_date = book_data.get('publishedDate', 'Unknown')
        published_year = published_date.split('-')[0] if published_date else 'Unknown'
        
        return {
            'title': title,
            'author': author,
            'summary': summary,
            'genres': genres,
            'page_count': page_count,
            'published_year': published_year
        }
    
    def create_embedding_text(self, book_metadata: Dict) -> str:
        """
        Combine book metadata into a single text string for embedding
        
        This is what we'll convert to a vector!
        
        Args:
            book_metadata: Dictionary with book info
            
        Returns:
            Combined text string ready for embedding
        """
        # Combine all relevant fields into one text
        # The embedding will capture ALL this information!
        text = f"""
Title: {book_metadata['title']}
Author: {book_metadata['author']}
Genres: {book_metadata['genres']}
Published: {book_metadata['published_year']}
Pages: {book_metadata['page_count']}

Summary: {book_metadata['summary']}
"""
        return text.strip()
    
    def batch_search_books(self, titles: List[str]) -> List[Dict]:
        """
        Search for multiple books at once
        
        Args:
            titles: List of book titles
            
        Returns:
            List of book metadata dictionaries
        """
        results = []
        
        for title in titles:
            book_data = self.search_book(title)
            if book_data:
                results.append(book_data)
        
        return results


# ============================================================================
# HELPER FUNCTION FOR TESTING
# ============================================================================

if __name__ == "__main__":
    """
    Test the BookService - run this file directly to test!
    
    Usage: python services/book_service.py
    """
    print("=" * 70)
    print("📚 TESTING BOOK SERVICE")
    print("=" * 70)
    print()
    
    # Create service instance
    service = BookService()
    
    # Test with a few books
    test_books = [
        "Harry Potter and the Sorcerer's Stone",
        "The Hobbit",
        "1984"
    ]
    
    for book_title in test_books:
        print(f"\n{'=' * 70}")
        metadata = service.search_book(book_title)
        
        if metadata:
            print(f"\n📖 Book Details:")
            print(f"   Title: {metadata['title']}")
            print(f"   Author: {metadata['author']}")
            print(f"   Genres: {metadata['genres']}")
            print(f"   Pages: {metadata['page_count']}")
            print(f"   Published: {metadata['published_year']}")
            print(f"   Summary: {metadata['summary'][:200]}...")
            
            print(f"\n📝 Text for embedding:")
            embedding_text = service.create_embedding_text(metadata)
            print(embedding_text[:300] + "...")

