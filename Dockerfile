# Use an official Python runtime as a parent image
# python:3.12-slim-bookworm is a good choice for smaller image size
FROM python:3.12-slim-bookworm

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container at /app
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project directory into the container's working directory
# This includes your Python scripts (reRankDocuments3.py, embedding.py, rag_utils.py)
# and your my_documents directory.
COPY . .

# Expose any ports if your application were a web server (not directly needed for this script)
# replace with actual port
EXPOSE 8000

# Command to run your embedding script (one-time index creation)
# You'll typically run this manually or as a separate step
# ENTRYPOINT ["python", "embedding.py"]

# Command to run your main RAG application script
# This will be the default command when you run the container
CMD ["python", "run.py"]