document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('question-form');
    const input = document.getElementById('question-input');
    const history = document.getElementById('chat-history');
    const loading = document.getElementById('loading-indicator');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const question = input.value.trim();

        if (!question) return;

        // Afficher le message de l'utilisateur
        addMessage(question, 'user');
        input.value = '';
        input.focus();

        // Afficher l'indicateur de chargement
        loading.style.display = 'flex';
        history.scrollTop = history.scrollHeight;

        try {
            // Appeler le backend
            const response = await fetch('http://127.0.0.1:5000/ask', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ question: question }),
            });

            if (!response.ok) {
                throw new Error(`Erreur HTTP: ${response.status}`);
            }

            const data = await response.json();
            
            // Cacher l'indicateur de chargement
            loading.style.display = 'none';

            // Afficher la réponse du bot
            addMessage(data.answer, 'bot');

        } catch (error) {
            console.error('Erreur:', error);
            loading.style.display = 'none';
            addMessage(`Désolé, une erreur est survenue. Vérifiez que le serveur Python est bien lancé. (${error.message})`, 'bot');
        }
    });

    function addMessage(text, sender) {
        const messageElement = document.createElement('div');
        messageElement.classList.add('message', `${sender}-message`);
        messageElement.textContent = text;
        history.appendChild(messageElement);
        history.scrollTop = history.scrollHeight;
    }
});
