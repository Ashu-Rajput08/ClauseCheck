DO $$
BEGIN
    EXECUTE format('CREATE ROLE cc_app LOGIN PASSWORD %L', pg_read_file('/run/cc/app'));
END $$;
GRANT USAGE, CREATE ON SCHEMA public TO cc_app;
