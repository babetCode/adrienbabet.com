---
date: '2025-09-19T22:39:36-06:00'
draft: false
title: 'Contact'
---

<form name="contact" method="POST" data-netlify="true">
  <p>
    <label>Your Name: <input type="text" name="name" required /></label>
  </p>
  <p>
    <label>Your Email: <input type="email" name="email" required /></label>
  </p>
  <p>
    <label>Message: <textarea name="message" required></textarea></label>
  </p>
  <p>
    <button type="submit">Send</button>
  </p>
</form>

<style>
    form {
    max-width: 500px;
    margin: 0 auto;
    padding: 20px;
    border: 2px solid black;
    border-radius: 8px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }

    .dark form {
        border: 1px solid white;
    }

    form p {
    margin-bottom: 15px;
    }

    form label {
    display: block;
    font-weight: bold;
    margin-bottom: 5px;
    }

    form input[type="text"],
    form input[type="email"],
    form select,
    form textarea {
    width: 100%;
    padding: 10px;
    border: 1px solid #ccc;
    border-radius: 4px;
    font-size: 14px;
    box-sizing: border-box;
    }

    form textarea {
    resize: vertical;
    min-height: 100px;
    }

    form button {
    display: inline-block;
    background-color: #007BFF;
    color: #fff;
    padding: 10px 15px;
    border: none;
    border-radius: 4px;
    font-size: 16px;
    cursor: pointer;
    transition: background-color 0.3s ease;
    display: block;
    margin: 0 auto;
    }

    form button:hover {
    background-color: #0056b3;
    }

    form select[multiple] {
    height: auto;
    }
</style>