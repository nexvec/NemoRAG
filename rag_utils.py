import os
from typing import Dict, Optional # Only import what's needed for this function

# --- NEW FUNCTION FOR PRINTING SOURCES ---
def print_rag_sources(
    response: Dict,
    max_sources_to_display: Optional[int] = 5,
    chunk_char_limit: Optional[int] = None # New parameter: Max characters to display per chunk
) -> None:
    """
    Prints detailed information about the source documents returned by a RAG query.

    Args:
        response (Dict): The response dictionary from a LangChain chain, expected to
                         contain a 'source_documents' key.
        max_sources_to_display (Optional[int]): The maximum number of source documents
                                                 to print detailed info for. Set to None
                                                 to display all. Defaults to 5.
        chunk_char_limit (Optional[int]): The maximum number of characters to display
                                          for the chunk content.
                                          - If None or 0, the chunk content is not displayed.
                                          - If a positive integer, that many characters are shown,
                                            followed by '...' if the chunk is longer.
                                          Defaults to None.
    """
    if 'source_documents' in response and response['source_documents']:
        print("\n--- Sources Used for Answer (Ordered by Relevance) ---")
        
        for i, doc in enumerate(response['source_documents']):
            if max_sources_to_display is not None and i >= max_sources_to_display:
                print(f"...and {len(response['source_documents']) - max_sources_to_display} more sources.")
                break 

            source_path = doc.metadata.get('source', 'N/A')
            source_filename = os.path.basename(source_path)
            
            page_info = ""
            find_instruction = ""
            
            if source_filename.lower().endswith('.pdf'):
                page_number = doc.metadata.get('page', 'N/A')
                page_info = f", Page: {page_number}" if page_number != 'N/A' else ""
                if page_number != 'N/A':
                    find_instruction = f"To find: Open '{source_filename}' and navigate to Page {page_number}. Then, search for content from this chunk."
                else:
                    find_instruction = f"To find: Open '{source_filename}' and search for content from this chunk."
            elif source_filename.lower().endswith('.docx'):
                page_info = "" 
                find_instruction = f"To find: Open '{source_filename}' and search for the beginning of the 'Chunk Content' below (e.g., copy a unique sentence)."
            else:
                page_info = f", Page: {doc.metadata.get('page', 'N/A')}" if doc.metadata.get('page', 'N/A') != 'N/A' else ""
                find_instruction = f"To find: Open '{source_filename}' and search for content from this chunk."
                
            relevance_score = doc.metadata.get('relevance_score', None)
            score_info = f" (Score: {relevance_score:.4f})" if relevance_score is not None else ""
            
            print(f"\n--- Source {i+1} ---")
            print(f"File: {source_filename}{page_info}{score_info}")
            print(f"Find Instructions: {find_instruction}")
            
            # --- MODIFIED CHUNK CONTENT DISPLAY LOGIC ---
            if chunk_char_limit is not None and chunk_char_limit > 0:
                chunk_content = doc.page_content
                if len(chunk_content) > chunk_char_limit:
                    display_content = chunk_content[:chunk_char_limit] + "..."
                    print(f"Chunk Content (first {len(display_content)-3} chars):\n{display_content}")
                else:
                    display_content = chunk_content
                    print(f"Chunk Content (first {len(display_content)} chars):\n{display_content}")
            else:
                print("Chunk Content: (Set 'chunk_char_limit' to a positive number to display a snippet)")
            
            print("---------------------\n") 
    else:
        print("\nNo source documents returned or found relevant for this query.")