// Additional JavaScript for enhanced interactivity

document.addEventListener('DOMContentLoaded', function() {
    // Add smooth scrolling
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
    
    // Add animation to result card when it appears
    const observer = new MutationObserver(function(mutations) {
        mutations.forEach(function(mutation) {
            if (mutation.type === 'attributes' && mutation.attributeName === 'style') {
                const resultContainer = document.getElementById('resultContainer');
                if (resultContainer && resultContainer.style.display !== 'none') {
                    resultContainer.style.animation = 'fadeInUp 0.5s ease';
                }
            }
        });
    });
    
    const resultContainer = document.getElementById('resultContainer');
    if (resultContainer) {
        observer.observe(resultContainer, { attributes: true });
    }
});

// Add CSS animation via JavaScript
const style = document.createElement('style');
style.textContent = `
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
`;
document.head.appendChild(style);

