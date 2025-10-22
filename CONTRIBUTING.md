# Contributing to Credit Card Fraud Detection System

Thank you for your interest in contributing to this project! This document provides guidelines for contributing to the Credit Card Fraud Detection System.

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- Git
- Virtual environment (recommended)

### Development Setup
1. Fork the repository
2. Clone your fork:
   ```bash
   git clone https://github.com/your-username/credit-card-fraud-detection.git
   cd credit-card-fraud-detection
   ```
3. Create a virtual environment:
   ```bash
   python -m venv fraud_detection_env
   source fraud_detection_env/bin/activate  # On Windows: fraud_detection_env\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-dev.txt
   ```

## 🛠️ Development Guidelines

### Code Style
- Follow PEP 8 Python style guidelines
- Use Black for code formatting: `black src/ web_app.py main.py`
- Use flake8 for linting: `flake8 src/ web_app.py main.py`
- Use type hints where appropriate

### Testing
- Write tests for new features
- Ensure all tests pass: `pytest`
- Maintain test coverage above 80%
- Test both unit and integration scenarios

### Documentation
- Update README.md for significant changes
- Add docstrings to new functions and classes
- Update API documentation for new endpoints
- Include examples in documentation

## 📝 Pull Request Process

1. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. Make your changes
3. Run tests and ensure they pass
4. Update documentation if needed
5. Commit your changes:
   ```bash
   git commit -m "Add: Brief description of your changes"
   ```
6. Push to your fork:
   ```bash
   git push origin feature/your-feature-name
   ```
7. Create a Pull Request

### Pull Request Guidelines
- Provide a clear description of changes
- Reference any related issues
- Include screenshots for UI changes
- Ensure CI checks pass
- Request review from maintainers

## 🐛 Bug Reports

When reporting bugs, please include:
- Python version and operating system
- Steps to reproduce the issue
- Expected vs actual behavior
- Error messages or logs
- Screenshots if applicable

## 💡 Feature Requests

For new features:
- Check if the feature already exists
- Describe the use case and benefits
- Provide implementation suggestions
- Consider backward compatibility

## 📋 Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help others learn and grow
- Follow professional communication standards

## 🏷️ Issue Labels

- `bug`: Something isn't working
- `enhancement`: New feature or request
- `documentation`: Improvements to docs
- `good first issue`: Good for newcomers
- `help wanted`: Extra attention needed

## 🤝 Recognition

Contributors will be recognized in:
- README.md acknowledgments
- Release notes for significant contributions
- GitHub contributor statistics

## 📞 Contact

For questions about contributing:
- Open an issue for public discussion
- Contact the maintainer: Sajan Sribalan Keetha

Thank you for contributing to making fraud detection more accessible and effective! 🛡️